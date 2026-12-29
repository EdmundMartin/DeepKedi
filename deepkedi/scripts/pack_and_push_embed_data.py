"""Pack a local 4-pillar embed dataset + SigLIP-2 memmap cache into ~19 clean files and push to HF.

Instead of uploading 390,000 tiny JPEGs (slow over HTTP) or streaming them row-by-row on an
expensive GPU pod, this packs each ``images/<source>/`` directory into one uncompressed ``.tar``
file (JPEGs are already compressed, so uncompressed tar packs & extracts at raw NVMe speed)
alongside ``manifests.tar`` and ``teacher_cache/{image_embeds.npy,text_embeds.npy,meta.json}``.

Any RunPod pod then pulls those ~19 files from ``edededdy/deepkedi-data-25b/embed_4pillar_400k``
in ~30 seconds, unpacks in parallel (~15s), and starts GPU training immediately!
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import tarfile
import time

from huggingface_hub import HfApi


def _load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, _, v = s.partition("=")
        v = v.strip().strip('"').strip("'")
        if v and k.strip() not in os.environ:
            os.environ[k.strip()] = v


def _get_hf_token() -> str:
    _load_dotenv()
    tok = (
        os.environ.get("DK_HF_TOKEN")
        or os.environ.get("KT_HF_TOKEN")
        or os.environ.get("CK_HF_TOKEN")
        or os.environ.get("HF_TOKEN")
    )
    if not tok:
        raise SystemExit("Set DK_HF_TOKEN (or HF_TOKEN) in .env with write access to the target HF dataset repo.")
    return tok


def pack_embed_dataset(
    source_dir: Path,
    pack_dir: Path,
    overwrite: bool = False,
) -> Path:
    """Pack ``source_dir`` into uncompressed per-source ``.tar`` archives + ``teacher_cache/``."""
    t0 = time.perf_counter()
    if not (source_dir / "train_manifest.jsonl").exists():
        raise FileNotFoundError(f"Missing train_manifest.jsonl in {source_dir}")

    pack_dir.mkdir(parents=True, exist_ok=True)
    img_tar_dir = pack_dir / "image_tars"
    img_tar_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pack manifests
    manifests_tar = pack_dir / "manifests.tar"
    if overwrite or not manifests_tar.exists():
        print(f"[Pack] Writing {manifests_tar}...", flush=True)
        with tarfile.open(manifests_tar, mode="w") as tf:
            for fname in (
                "unique_train_manifest.jsonl",
                "train_manifest.jsonl",
                "val_manifest.jsonl",
                "mix_summary.json",
            ):
                p = source_dir / fname
                if p.exists():
                    tf.add(p, arcname=fname)

    # 2. Pack each images/<source>/ folder into one uncompressed .tar (keeps relative path images/<source>/...)
    images_root = source_dir / "images"
    source_dirs = sorted(d for d in images_root.iterdir() if d.is_dir())
    for idx, sdir in enumerate(source_dirs, start=1):
        out_tar = img_tar_dir / f"{sdir.name}.tar"
        tmp_tar = img_tar_dir / f"{sdir.name}.tar.tmp"
        if out_tar.exists() and not overwrite:
            mb = out_tar.stat().st_size / (1024 * 1024)
            print(f"[Pack] ({idx:2d}/{len(source_dirs)}) Skip existing {out_tar.name} ({mb:.1f} MB)", flush=True)
            continue
        t_s = time.perf_counter()
        with tarfile.open(tmp_tar, mode="w") as tf:
            tf.add(sdir, arcname=f"images/{sdir.name}")
        tmp_tar.replace(out_tar)
        mb = out_tar.stat().st_size / (1024 * 1024)
        print(
            f"[Pack] ({idx:2d}/{len(source_dirs)}) Packed {out_tar.name:34s} | {mb:7.1f} MB | {time.perf_counter()-t_s:.1f}s",
            flush=True,
        )

    # 3. Hardlink (or copy) teacher_cache files so upload_folder sees them directly with zero extra disk
    src_tc = source_dir / "teacher_cache"
    dst_tc = pack_dir / "teacher_cache"
    if src_tc.exists():
        dst_tc.mkdir(parents=True, exist_ok=True)
        for fname in ("image_embeds.npy", "text_embeds.npy", "meta.json"):
            sp = src_tc / fname
            dp = dst_tc / fname
            if not sp.exists():
                continue
            if dp.exists():
                if overwrite:
                    dp.unlink()
                else:
                    continue
            try:
                os.link(sp, dp)
            except OSError:
                shutil.copy2(sp, dp)
        print(f"[Pack] Linked teacher_cache -> {dst_tc}", flush=True)

    total_gb = sum(f.stat().st_size for f in pack_dir.rglob("*") if f.is_file()) / (1024 ** 3)
    n_files = sum(1 for f in pack_dir.rglob("*") if f.is_file())
    print(f"[Pack] Done in {time.perf_counter()-t0:.1f}s: {n_files} files, {total_gb:.2f} GB total at {pack_dir}", flush=True)
    return pack_dir


def push_packed_dataset(
    pack_dir: Path,
    repo_id: str,
    path_in_repo: str = "embed_4pillar_400k",
) -> None:
    tok = _get_hf_token()
    api = HfApi(token=tok)
    try:
        api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    except Exception as e:
        print(f"[Push] create_repo note (expected for single-repo fine-grained token): {e}", flush=True)

    print(f"[Push] Uploading {pack_dir} -> hf://datasets/{repo_id}/{path_in_repo} ...", flush=True)
    # Upload file-by-file or via upload_folder (only ~19 files, resumable via HF Xet/LFS!)
    all_files = sorted(f for f in pack_dir.rglob("*") if f.is_file() and not f.name.endswith(".tmp"))
    existing = set()
    try:
        existing = set(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
    except Exception:
        pass

    for idx, fpath in enumerate(all_files, start=1):
        rel = fpath.relative_to(pack_dir).as_posix()
        repo_path = f"{path_in_repo.strip('/')}/{rel}" if path_in_repo.strip("/") else rel
        mb = fpath.stat().st_size / (1024 * 1024)
        if repo_path in existing and not fpath.name.endswith(".json"):
            print(f"  [Skip ] ({idx:2d}/{len(all_files)}) Already on HF: {repo_path} ({mb:.1f} MB)", flush=True)
            continue
        t_s = time.perf_counter()
        print(f"  [Up   ] ({idx:2d}/{len(all_files)}) {repo_path} ({mb:.1f} MB)...", flush=True)
        api.upload_file(
            path_or_fileobj=str(fpath),
            path_in_repo=repo_path,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Upload {repo_path}",
        )
        print(f"          done in {time.perf_counter()-t_s:.1f}s", flush=True)

    print(f"[Push] Complete! Ready at hf://datasets/{repo_id}/{path_in_repo}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pack local 4-pillar embed dataset into tar shards and push to HF")
    p.add_argument("--source-dir", type=str, default="data/embed_4pillar_400k")
    p.add_argument("--pack-dir", type=str, default="data/embed_4pillar_400k_pack")
    p.add_argument("--repo", type=str, default="edededdy/deepkedi-data-25b")
    p.add_argument("--subdir", type=str, default="embed_4pillar_400k")
    p.add_argument("--pack-only", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    pack_dir = pack_embed_dataset(Path(args.source_dir), Path(args.pack_dir), overwrite=args.overwrite)
    if not args.pack_only:
        push_packed_dataset(pack_dir, repo_id=args.repo, path_in_repo=args.subdir)


if __name__ == "__main__":
    main()
