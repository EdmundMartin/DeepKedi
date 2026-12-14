"""Train DeepKedi on RunPod from this repo (ported from KediTherapist's cloud.py).

How it fits together:
  * code     - each pod clones the public GitHub repo at an exact commit (so commit and push first)
  * data     - EITHER a private Hugging Face dataset repo (upload once with `push-data`)
               OR streamed/built directly on the pod from our ungated 4-domain mix (`--build-mix`)
  * outputs  - checkpoints, metrics, GGUF, and logs sync every N minutes to a private Hugging Face
               model repo (default edededdy/deepkedi-runs, one folder per run), so a run survives
               its pod and resumes automatically when launched again; `pull` copies them into
               checkpoints/<run>/
  * clean-up - the pod terminates itself when training ends (or after --max-hours)

Credentials, in .env (gitignored; see .env.example) or as environment variables, never on the CLI:
  RUNPOD_API_KEY  your RunPod API key (Settings -> API Keys)
  DK_HF_TOKEN     a fine-grained Hugging Face token (KT_HF_TOKEN / CK_HF_TOKEN / HF_TOKEN also
                  accepted as fallbacks). Scope it to:
                    - Write access to your runs repo (e.g. edededdy/deepkedi-runs)
                    - Read access to your private dataset repo (ONLY if using --data-repo)

Examples (Windows PowerShell):
    # Option A: Build 12B-token 4-domain mix directly on the RunPod pod (no 24GB home upload!)
    .\\.venv\\Scripts\\python.exe cloud.py launch deepkedi_216m_stage1 `
        --build-mix stage1_pretrain --build-tokens 9600000000 --data-name mix_stage1 `
        --gpu "NVIDIA H100 80GB HBM3" "NVIDIA H100 PCIe" "NVIDIA GeForce RTX 5090" `
        --cloud COMMUNITY --disk 100 --max-hours 6 `
        --train-args "--preset deepkedi-216m-a98m-mla-moe --stage pretrain --seq-len 2048 --micro-batch 16 --grad-accum 16 --max-tokens 9600000000 --optimizer muon_adamw --lr 8e-4 --muon-lr 1.5e-2 --schedule wsd --wsd-decay-frac 0.05 --dtype bf16 --compile"

    # Option B: Pre-upload a dataset once to a private HF dataset repo, then launch pods against it
    .\\.venv\\Scripts\\python.exe cloud.py push-data data/mix_stage1 --repo edededdy/deepkedi-data-mix4
    .\\.venv\\Scripts\\python.exe cloud.py launch deepkedi_216m_stage1 --data-repo edededdy/deepkedi-data-mix4 --data-name mix_stage1 ...

    .\\.venv\\Scripts\\python.exe cloud.py list
    .\\.venv\\Scripts\\python.exe cloud.py logs deepkedi_216m_stage1
    .\\.venv\\Scripts\\python.exe cloud.py pull deepkedi_216m_stage1
    .\\.venv\\Scripts\\python.exe cloud.py watch deepkedi_216m_stage1 <pod-id>
    .\\.venv\\Scripts\\python.exe cloud.py squash-watch deepkedi_216m_stage1
    .\\.venv\\Scripts\\python.exe cloud.py terminate <pod-id>
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import urllib.error
import urllib.request

API = "https://api.runpod.io/v2"
DEFAULT_REPO_URL = "https://github.com/EdmundMartin/DeepKedi.git"
DEFAULT_IMAGE = "pytorch/pytorch:2.9.1-cuda12.8-cudnn9-devel"
DEFAULT_RUNS_REPO = "edededdy/deepkedi-runs"
CUDA_VERSIONS = ["13.0", "12.9", "12.8", "12.7", "12.6", "12.5", "12.4", "12.3", "12.2", "12.1", "12.0", "11.8"]
LAUNCHES = Path("checkpoints/cloud_launches.jsonl")


def load_dotenv(path: Path = Path(__file__).resolve().parent / ".env") -> None:
    """Load KEY=VALUE lines from .env (gitignored) into os.environ; existing env vars win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip().strip('"').strip("'")
        if value and key.strip() not in os.environ:
            os.environ[key.strip()] = value


def runpod(method: str, path: str, body: dict | None = None) -> dict | list:
    key = os.environ.get("RUNPOD_API_KEY")
    if not key:
        raise SystemExit("set RUNPOD_API_KEY in .env or environment (RunPod -> Settings -> API Keys)")
    req = urllib.request.Request(
        f"{API}{path}",
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "User-Agent": "deepkedi-cloud/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        raise SystemExit(f"RunPod API {method} {path} failed: {e.code} {e.read().decode(errors='replace')[:500]}")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def resolve_repo_urls(repo_url_override: str | None = None) -> tuple[str, str]:
    """Return ``(clone_url, raw_github_base_url)`` from override, ``DK_REPO_URL``, ``git origin``, or default."""
    url = repo_url_override or os.environ.get("DK_REPO_URL")
    if not url:
        try:
            url = git("remote", "get-url", "origin")
        except (subprocess.CalledProcessError, FileNotFoundError):
            url = DEFAULT_REPO_URL

    ssh_match = re.match(r"^git@github\.com:([^/]+/[^/]+?)(?:\.git)?$", url)
    if ssh_match:
        slug = ssh_match.group(1)
        return f"https://github.com/{slug}.git", f"https://raw.githubusercontent.com/{slug}"

    https_match = re.match(r"^https?://github\.com/([^/]+/[^/]+?)(?:\.git)?/?$", url)
    if https_match:
        slug = https_match.group(1)
        return f"https://github.com/{slug}.git", f"https://raw.githubusercontent.com/{slug}"

    raise SystemExit(f"Unsupported GitHub repo URL '{url}'; expected https://github.com/<owner>/<repo>.git")


def pushed_commit(allow_dirty: bool, dry_run: bool = False) -> str:
    """Commit hash pods will clone: must be committed and pushed to GitHub."""
    try:
        dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
        head = git("rev-parse", "HEAD")
    except (subprocess.CalledProcessError, FileNotFoundError):
        if dry_run:
            print("(dry run: not a git repository yet; real launch requires git init/commit/push to GitHub)")
            return "HEAD"
        raise SystemExit("not a git repository: initialize git, commit, and push to GitHub before launching a pod")

    if dirty and not allow_dirty and not dry_run:
        raise SystemExit("uncommitted changes to tracked files: commit and push them first (or --allow-dirty)")
    try:
        git("fetch", "-q", "origin")
        on_github = bool(git("branch", "-r", "--contains", head))
    except subprocess.CalledProcessError:
        on_github = False
    if not on_github:
        if not dry_run:
            raise SystemExit(f"commit {head[:8]} isn't on GitHub yet: git push first")
        print(f"(dry run: commit {head[:8]} isn't on GitHub yet; a real launch would refuse)")
    return head


def hf_token() -> str:
    tok = (
        os.environ.get("DK_HF_TOKEN")
        or os.environ.get("KT_HF_TOKEN")
        or os.environ.get("CK_HF_TOKEN")
        or os.environ.get("HF_TOKEN")
    )
    if not tok:
        raise SystemExit(
            "set DK_HF_TOKEN (or KT_HF_TOKEN / HF_TOKEN) in .env to a fine-grained Hugging Face token "
            "with write access to your runs repo (and read access to --data-repo if using a private dataset repo)"
        )
    return tok


def cmd_push_data(a) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("DK_HF_TOKEN") or os.environ.get("KT_HF_TOKEN") or os.environ.get("HF_TOKEN"))
    api.create_repo(a.repo, repo_type="dataset", private=True, exist_ok=True)
    print(f"uploading {a.dir} -> {a.repo} (private dataset); resumable, re-run if interrupted")
    if hasattr(api, "upload_large_folder"):
        api.upload_large_folder(repo_id=a.repo, repo_type="dataset", folder_path=a.dir)
    else:
        api.upload_folder(
            repo_id=a.repo,
            repo_type="dataset",
            folder_path=a.dir,
            commit_message=f"Upload {Path(a.dir).name}",
        )
    print("done")


def build_launch_body(a, ref: str, repo_url: str, raw_url: str, gpu_id: str | None = None) -> tuple[dict, dict]:
    """Build ``(pod_request_body, redacted_display_body)`` for RunPod REST API v2 (``POST /v2/pods``)."""
    has_data = bool(a.data_repo or a.build_mix)
    if not a.command and not (has_data and a.data_name and a.train_args):
        raise SystemExit("give (--data-repo or --build-mix) + --data-name + --train-args, or --command")

    env = {
        "DK_REPO": repo_url,
        "DK_REF": ref,
        "DK_RUN": a.run,
        "DK_DATA_REPO": a.data_repo,
        "DK_DATA_SUBDIR": a.data_subdir,
        "DK_DATA_NAME": a.data_name,
        "DK_BUILD_MIX": a.build_mix,
        "DK_BUILD_TOKENS": str(a.build_tokens),
        "DK_BUILD_VOCAB": str(a.build_vocab),
        "DK_RUNS_REPO": a.runs_repo,
        "DK_INIT_RUN": a.init_run or "",
        "DK_TRAIN_ARGS": a.train_args,
        "DK_SYNC_MINUTES": str(a.sync_minutes),
        "DK_MAX_HOURS": str(a.max_hours),
        "DK_AUTOTERMINATE": "0" if a.keep_pod else "1",
        "DK_CMD": a.command or "",
    }
    start = (
        "(command -v curl >/dev/null || (apt-get update -qq && apt-get install -y -qq curl)) && "
        f"curl -fsSL {raw_url}/{ref}/cloud/bootstrap.sh -o /tmp/bootstrap.sh && bash /tmp/bootstrap.sh"
    )
    selected_gpu = gpu_id or (a.gpu[0] if isinstance(a.gpu, list) else a.gpu)
    gpu_cfg: dict = {"id": selected_gpu, "count": a.gpu_count}
    if a.min_cuda:
        gpu_cfg["minCudaVersion"] = a.min_cuda

    body: dict = {
        "name": f"deepkedi-{a.run}",
        "image": a.image,
        "cloud": a.cloud,
        "disk": a.disk,
        "gpu": gpu_cfg,
        "entrypoint": ["bash", "-lc"],
        "cmd": [start],
        "env": env,
    }
    if getattr(a, "data_centers", None):
        body["dataCenterIds"] = a.data_centers
    shown = {**body, "env": {**env, "HF_TOKEN": "<DK_HF_TOKEN>"}}
    return body, shown


def _list_pods() -> list[dict]:
    res = runpod("GET", "/pods")
    if isinstance(res, dict):
        return list(res.get("pods") or [])
    return list(res or [])


def cmd_launch(a) -> None:
    ref = pushed_commit(a.allow_dirty, a.dry_run)
    repo_url, raw_url = resolve_repo_urls(a.repo_url)
    gpu_choices = a.gpu if isinstance(a.gpu, list) else [a.gpu]
    body, shown = build_launch_body(a, ref=ref, repo_url=repo_url, raw_url=raw_url, gpu_id=gpu_choices[0])
    if a.dry_run:
        print(json.dumps(shown, indent=2))
        return
    token = hf_token()
    from huggingface_hub import HfApi
    from huggingface_hub.utils import HfHubHTTPError

    try:
        HfApi(token=token).create_repo(a.runs_repo, private=True, exist_ok=True)
    except HfHubHTTPError as exc:
        if exc.response is not None and exc.response.status_code == 403:
            print(f"note: create_repo 403 on '{a.runs_repo}' (expected for single-repo fine-grained token; assuming repo exists)")
        else:
            raise

    pod = None
    last_err = None
    for gpu_id in gpu_choices:
        body, shown = build_launch_body(a, ref=ref, repo_url=repo_url, raw_url=raw_url, gpu_id=gpu_id)
        body["env"]["HF_TOKEN"] = token
        try:
            pod = runpod("POST", "/pods", body)
            break
        except SystemExit as e:
            last_err = e
            if len(gpu_choices) > 1:
                print(f"GPU '{gpu_id}' unavailable ({e}); trying next GPU...", flush=True)
    if pod is None:
        raise last_err or SystemExit("Failed to launch pod")

    gpu_name = (pod.get("gpu") or {}).get("id") or (pod.get("gpu") or {}).get("displayName") or gpu_choices[0]
    cost = pod.get("cost") if pod.get("cost") is not None else pod.get("costPerHr", "?")
    LAUNCHES.parent.mkdir(exist_ok=True)
    with LAUNCHES.open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "pod": pod.get("id"),
                    "run": a.run,
                    "ref": ref,
                    "gpu": gpu_name,
                    "cost_per_hr": cost,
                    "request": shown,
                }
            )
            + "\n"
        )
    print(f"launched pod {pod.get('id')} for run {a.run} at {ref[:8]}: {gpu_name}, ${cost}/hr")
    print(f"  checkpoints + logs sync to https://huggingface.co/{a.runs_repo}/tree/main/{a.run} every {a.sync_minutes} min")
    print(f"  follow: python cloud.py logs {a.run}   |   stop: python cloud.py terminate {pod.get('id')}")


def cmd_list(_a) -> None:
    pods = _list_pods()
    if not pods:
        print("no pods")
    for p in pods:
        status = p.get("status") or p.get("desiredStatus", "?")
        gpu_name = (p.get("gpu") or {}).get("id") or (p.get("gpu") or {}).get("displayName", "")
        cost = p.get("cost") if p.get("cost") is not None else p.get("costPerHr", "?")
        print(f"{p['id']:16s} {status:12s} {p.get('name', ''):32s} {gpu_name:24s} ${cost}/hr")


def cmd_gpus(_a) -> None:
    """Query live RunPod GPU stock and hourly prices (Community & Secure Cloud)."""
    key = os.environ.get("RUNPOD_API_KEY")
    if not key:
        raise SystemExit("set RUNPOD_API_KEY in .env or environment")
    query = {
        "query": (
            "{ gpuTypes { id displayName memoryInGb communityPrice securePrice "
            "lowestPrice(input: {gpuCount: 1}) { uninterruptablePrice stockStatus } } }"
        )
    }
    req = urllib.request.Request(
        "https://api.runpod.io/graphql",
        data=json.dumps(query).encode(),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "User-Agent": "deepkedi-cloud/1.0",
        },
    )
    data = json.loads(urllib.request.urlopen(req, timeout=30).read())["data"]["gpuTypes"]
    rows = []
    for g in data:
        lp = g.get("lowestPrice") or {}
        st = lp.get("stockStatus") or ""
        cp = g.get("communityPrice")
        sp = g.get("securePrice")
        if g.get("memoryInGb", 0) >= 24 and st:
            rows.append((cp if cp is not None else (sp or 999), g["id"], g["memoryInGb"], cp, sp, st))
    rows.sort()
    print(f"{'GPU ID':44s} | {'VRAM':>5s} | {'Comm/hr':>8s} | {'Sec/hr':>8s} | Stock")
    print("-" * 82)
    for _, gid, mem, cp, sp, st in rows:
        cp_s = f"${cp:.2f}" if cp is not None else "-"
        sp_s = f"${sp:.2f}" if sp is not None else "-"
        print(f"{gid:44s} | {mem:3d}GB | {cp_s:>8s} | {sp_s:>8s} | {st}")


def cmd_terminate(a) -> None:
    runpod("DELETE", f"/pods/{a.pod}")
    print(f"terminated {a.pod} (synced checkpoints stay in the runs repo)")


def _run_finished(run: str, runs_repo: str) -> bool:
    """True once a final checkpoint marker has synced to the runs repo."""
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("DK_HF_TOKEN") or os.environ.get("KT_HF_TOKEN") or os.environ.get("HF_TOKEN"))
    try:
        for fname in (
            f"{run}/checkpoint_pretrain_final/model.safetensors",
            f"{run}/checkpoint_anneal_final/model.safetensors",
            f"{run}/grpo/checkpoint_grpo/model.safetensors",
            f"{run}/DONE",
        ):
            if api.file_exists(runs_repo, fname):
                return True
        return False
    except Exception:
        return False


def cmd_squash_watch(a) -> None:
    """Squash the runs repo's git history right after each new sync commit to save HF storage."""
    import time
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("DK_HF_TOKEN") or os.environ.get("KT_HF_TOKEN") or os.environ.get("HF_TOKEN"))
    seen = api.list_repo_commits(a.runs_repo)[0].commit_id
    print(f"watching {a.runs_repo}: squashing {a.delay:.0f}s after each new '{a.run}: sync' commit", flush=True)
    while True:
        try:
            head = api.list_repo_commits(a.runs_repo)[0]
            if head.commit_id != seen and head.title == f"{a.run}: sync":
                time.sleep(a.delay)
                api.super_squash_history(a.runs_repo, commit_message=f"Squash history after {a.run} sync")
                print(f"{time.strftime('%H:%M')} squashed after sync {head.commit_id[:8]}", flush=True)
                head = api.list_repo_commits(a.runs_repo)[0]
            seen = head.commit_id
        except Exception as e:
            print(f"{time.strftime('%H:%M')} check failed, retrying: {type(e).__name__}: {e}", flush=True)
        time.sleep(a.every * 60)


def cmd_watch(a) -> None:
    """Safety net for self-termination: terminate pod once its run has finished and synced."""
    import time

    ended = None
    print(f"watching pod {a.pod} (run {a.run}); checking every {a.every} min, grace {a.grace} min after the end")
    while True:
        try:
            if not any(p["id"] == a.pod for p in _list_pods()):
                print(f"pod {a.pod} is gone" + (" (deleted itself)" if ended else ""))
                return
            if ended is None and _run_finished(a.run, a.runs_repo):
                ended = time.time()
                print(f"{time.strftime('%H:%M')} run finished and synced; giving the pod {a.grace} min to delete itself")
            if ended is not None and time.time() - ended >= a.grace * 60:
                print(f"{time.strftime('%H:%M')} pod still up: terminating")
                cmd_terminate(a)
                return
        except Exception as e:
            print(f"{time.strftime('%H:%M')} check failed, retrying in {a.every} min: {type(e).__name__}: {e}", flush=True)
        time.sleep(a.every * 60)


def _download(run: str, runs_repo: str, patterns: list[str]) -> Path:
    from huggingface_hub import snapshot_download

    tok = os.environ.get("DK_HF_TOKEN") or os.environ.get("KT_HF_TOKEN") or os.environ.get("HF_TOKEN")
    return (
        Path(
            snapshot_download(
                runs_repo,
                token=tok,
                allow_patterns=[f"{run}/{p}" for p in patterns],
                local_dir="checkpoints/.synced",
            )
        )
        / run
    )


def cmd_logs(a) -> None:
    f = _download(a.run, a.runs_repo, [f"{a.run}.out"]) / f"{a.run}.out"
    if not f.exists():
        raise SystemExit(
            f"no log synced for {a.run} yet (start-up takes a few minutes, then syncs every --sync-minutes)"
        )
    lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
    print("\n".join(lines[-a.lines :]))


def cmd_pull(a) -> None:
    import shutil

    patterns = (
        ["checkpoint_*/*", "tokenizer/*", "*.gguf", "*.jsonl", "*.out", "grpo/**", "sft/**"]
        if getattr(a, "weights_only", False)
        else ["**"]
    )
    d = _download(a.run, a.runs_repo, patterns)
    out = Path("checkpoints") / a.run
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(d.rglob("*")):
        if f.is_dir():
            continue
        rel = f.relative_to(d)
        target = out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and not a.overwrite and f.suffix in {".safetensors", ".pt", ".gguf"}:
            print(f"  skip {rel} (exists; --overwrite to replace)")
            continue
        shutil.copy2(f, target)
        print(f"  {str(rel):48s} {f.stat().st_size / 1e6:8.1f} MB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("push-data", help="upload a prepared dataset dir to a private HF dataset repo")
    p.add_argument("dir")
    p.add_argument("--repo", required=True)
    p.set_defaults(fn=cmd_push_data)

    p = sub.add_parser("launch", help="start a RunPod pod that trains one DeepKedi run")
    p.add_argument("run", help="run name (subfolder inside runs repo & local checkpoints/<run>/)")
    p.add_argument("--data-repo", default="", help="Optional private HF dataset repo holding prebuilt shards")
    p.add_argument("--data-subdir", default="", help="Optional subfolder inside --data-repo (e.g. 'stage1' or 'stage2')")
    p.add_argument("--data-name", default="", help="Local dataset dir name on the pod (data/<name>)")
    p.add_argument("--build-mix", default="", help="Build 4-domain mix directly on pod: stage1_pretrain or stage2_anneal")
    p.add_argument("--build-tokens", type=int, default=9_600_000_000, help="Tokens to build if --build-mix is set")
    p.add_argument("--build-vocab", type=int, default=32768, help="BPE vocab size if --build-mix is set")
    p.add_argument("--init-run", default="", help="Optional prior run name in runs-repo to initialize weights + tokenizer from (e.g. Stage 1 -> Stage 2)")
    p.add_argument(
        "--train-args",
        default="",
        help="deepkedi.scripts.train_runpod arguments (excluding --data-dir/--output-dir/--resume)",
    )
    p.add_argument(
        "--command",
        default=None,
        help="Optional custom shell command (from repo root) instead of train_runpod.py",
    )
    p.add_argument("--repo-url", default=None, help="GitHub repo URL to clone on pod (default: git origin or DK_REPO_URL)")
    p.add_argument(
        "--gpu",
        nargs="+",
        default=["NVIDIA H100 80GB HBM3", "NVIDIA H100 PCIe", "NVIDIA GeForce RTX 5090"],
        help="RunPod GPU type IDs in priority order",
    )
    p.add_argument("--gpu-count", type=int, default=1)
    p.add_argument("--cloud", choices=["COMMUNITY", "SECURE"], default="COMMUNITY")
    p.add_argument("--image", default=DEFAULT_IMAGE)
    p.add_argument("--min-cuda", default="12.8", choices=CUDA_VERSIONS)
    p.add_argument("--disk", type=int, default=100, help="Container disk in GB (24GB shards + checkpoints)")
    p.add_argument("--data-centers", nargs="+", default=None)
    p.add_argument("--runs-repo", default=DEFAULT_RUNS_REPO)
    p.add_argument("--sync-minutes", type=int, default=30)
    p.add_argument("--max-hours", type=float, default=6.0, help="Hard safety cap; saves checkpoint & self-terminates")
    p.add_argument("--keep-pod", action="store_true", help="Do not auto-terminate pod when training ends")
    p.add_argument("--allow-dirty", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Print the RunPod API JSON without launching")
    p.set_defaults(fn=cmd_launch)

    sub.add_parser("list", help="list your RunPod pods").set_defaults(fn=cmd_list)
    sub.add_parser("gpus", help="list live RunPod GPU stock and pricing").set_defaults(fn=cmd_gpus)
    p = sub.add_parser("terminate", help="terminate a RunPod pod")
    p.add_argument("pod")
    p.set_defaults(fn=cmd_terminate)

    p = sub.add_parser("watch", help="terminate pod once its run has finished and synced")
    p.add_argument("run")
    p.add_argument("pod")
    p.add_argument("--runs-repo", default=DEFAULT_RUNS_REPO)
    p.add_argument("--every", type=float, default=5)
    p.add_argument("--grace", type=float, default=10)
    p.set_defaults(fn=cmd_watch)

    p = sub.add_parser("squash-watch", help="squash runs repo history after each sync to save storage")
    p.add_argument("run")
    p.add_argument("--runs-repo", default=DEFAULT_RUNS_REPO)
    p.add_argument("--every", type=float, default=1)
    p.add_argument("--delay", type=float, default=60)
    p.set_defaults(fn=cmd_squash_watch)

    for name, fn, help_ in (
        ("logs", cmd_logs, "tail a run's synced training log"),
        ("pull", cmd_pull, "copy a run's synced checkpoints, GGUF, and logs into checkpoints/<run>/"),
    ):
        p = sub.add_parser(name, help=help_)
        p.add_argument("run")
        p.add_argument("--runs-repo", default=DEFAULT_RUNS_REPO)
        if name == "logs":
            p.add_argument("--lines", type=int, default=30)
        else:
            p.add_argument("--overwrite", action="store_true")
            p.add_argument("--weights-only", action="store_true", help="Skip large latest/trainer_state.pt optimizer checkpoints")
        p.set_defaults(fn=fn)

    load_dotenv()
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
