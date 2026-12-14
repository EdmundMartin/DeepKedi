"""CLI: Upload DeepKedi checkpoints, tokenizer, GGUF, & auto-generated Model Card to HuggingFace Hub.

Designed for HuggingFace **Fine-Grained Personal Access Tokens** (least-privilege):
  1. Create an empty model repo on HuggingFace (e.g. ``username/DeepKedi-216M-A98M-MLA-MoE``).
  2. At https://huggingface.co/settings/tokens -> Create new token -> Fine-grained:
     - Under Repositories: grant **Write access to contents/settings** ONLY for that repo
       (or tick "Create repositories" if you want this script to create it automatically).
  3. Export ``HF_TOKEN=hf_...`` and run this script (or pass ``HF_REPO_ID=...`` to ``runpod/launch.sh``).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

from huggingface_hub import HfApi
from huggingface_hub.utils import HfHubHTTPError

from deepkedi.config import ModelConfig


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _build_model_card(cfg: ModelConfig, repo_id: str, extra_notes: str = "") -> str:
    eff_depth = cfg.effective_depth
    moe_desc = (
        f"{cfg.moe.num_routed_experts} routed (top-{cfg.moe.top_k}) + {cfg.moe.num_shared_experts} shared, aux-loss-free balancing"
        if cfg.ffn_type == "moe"
        else "Dense SwiGLU"
    )
    loop_desc = (
        f"Looped (Prelude {cfg.loop.prelude_layers} + Core {cfg.loop.core_layers} x {cfg.loop.num_loops} + Coda {cfg.loop.coda_layers})"
        if cfg.loop.enabled
        else f"Non-Looped ({cfg.n_layers} layers)"
    )
    return f"""---
license: apache-2.0
tags:
  - deepkedi
  - moe
  - mla
  - reasoning
  - tool-use
---

# {repo_id}

Trained with the **DeepKedi** multipurpose LLM framework (supporting system prompts, `<|think|>` reasoning traces, and structured `<|tool_call|>` / `<|tool_response|>` agent loops).

## Architecture Summary
- **Model Name:** `{cfg.name}` (`{cfg.arch_family}`)
- **Hidden Size (`d_model`):** `{cfg.d_model}`
- **Depth:** {loop_desc} (effective depth: `{eff_depth}`)
- **Attention:** `{cfg.attention.attn_type}` (`n_heads={cfg.attention.n_heads}`, `head_dim={cfg.attention.head_dim}`, `kv_lora_rank={cfg.attention.kv_lora_rank}`)
- **FFN:** {moe_desc}
- **Vocab Size:** `{cfg.vocab_size}` (balanced 4-domain BPE with single-digit splitting)
- **Context Length:** `{cfg.max_seq_len}` (`RoPE theta={cfg.attention.rope_theta}`)

## Data Mix
4-domain 3-stage curriculum (100% open & ungated):
- **General & Chat:** FineWeb-Edu, SmolTalk, Tulu-3 SFT Mixture
- **Science:** Cosmopedia-v2, Cosmopedia OpenStax / Stanford / Khan Academy
- **Code:** CodeParrot-Clean, NVIDIA OpenCodeInstruct, CodeFeedback-Filtered-Instruction
- **Math & Tools:** FineMath-4plus, InfiWebMath-4plus, Hermes Function Calling v1 + GRPO verifiable rewards

{extra_notes}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload DeepKedi checkpoint to HuggingFace Hub (fine-grained token safe).")
    parser.add_argument("--checkpoint-dir", type=str, required=True, help="Directory with model.safetensors & config.json.")
    parser.add_argument("--tokenizer-dir", type=str, required=True, help="Tokenizer directory to include in repo.")
    parser.add_argument("--repo-id", type=str, required=True, help="Target HF model repo, e.g. username/DeepKedi-216M-A98M-MLA-MoE.")
    parser.add_argument("--gguf-path", type=str, default=None, help="Optional .gguf file to upload alongside safetensors.")
    parser.add_argument("--readme-path", type=str, default=None, help="Optional custom README.md model card path.")
    parser.add_argument(
        "--extra-file",
        type=str,
        action="append",
        default=[],
        help="Optional extra file(s) to include in repo root (e.g. banner image).",
    )
    parser.add_argument("--path-in-repo", type=str, default="", help="Optional subfolder inside the HF repo (e.g. 'stage1').")
    parser.add_argument("--private", action="store_true", help="Create repo as private if creating automatically.")
    parser.add_argument("--commit-message", type=str, default="Upload DeepKedi checkpoint")
    args = parser.parse_args()

    _load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    token = (
        os.environ.get("DK_HF_TOKEN")
        or os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )
    api = HfApi(token=token)

    ckpt_dir = Path(args.checkpoint_dir)
    tok_dir = Path(args.tokenizer_dir)
    cfg = ModelConfig.load(ckpt_dir / "config.json")

    # Try creating the repo if it doesn't exist; fine-grained tokens scoped to an
    # already-created repo may return 403 on create_repo even though upload works!
    try:
        api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    except HfHubHTTPError as exc:
        if exc.response is not None and exc.response.status_code == 403:
            print(
                f"[HF Upload] Note: create_repo returned 403 (normal for a fine-grained token "
                f"scoped to an existing repo '{args.repo_id}'). Proceeding directly to upload..."
            )
        else:
            raise

    try:
        # Stage clean bundle in a temp folder (weights + config + tokenizer + README)
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            for fname in ("model.safetensors", "config.json", "meta.json"):
                src = ckpt_dir / fname
                if src.exists():
                    (stage / fname).write_bytes(src.read_bytes())

            for tok_file in tok_dir.iterdir():
                if tok_file.is_file():
                    (stage / tok_file.name).write_bytes(tok_file.read_bytes())

            for extra in args.extra_file:
                ep = Path(extra)
                if ep.exists():
                    (stage / ep.name).write_bytes(ep.read_bytes())

            if not args.path_in_repo:
                if args.readme_path:
                    (stage / "README.md").write_text(
                        Path(args.readme_path).read_text(encoding="utf-8"), encoding="utf-8"
                    )
                else:
                    (stage / "README.md").write_text(
                        _build_model_card(cfg, args.repo_id), encoding="utf-8"
                    )

            api.upload_folder(
                folder_path=str(stage),
                repo_id=args.repo_id,
                repo_type="model",
                path_in_repo=args.path_in_repo or None,
                commit_message=args.commit_message,
            )

            if args.gguf_path:
                gp = Path(args.gguf_path)
                dest_name = f"{args.path_in_repo}/{gp.name}".lstrip("/") if args.path_in_repo else gp.name
                api.upload_file(
                    path_or_fileobj=str(gp),
                    path_in_repo=dest_name,
                    repo_id=args.repo_id,
                    repo_type="model",
                    commit_message=f"Upload GGUF {gp.name}",
                )
        print(f"[HF Upload] Success! Uploaded to https://huggingface.co/{args.repo_id}")
    except HfHubHTTPError as exc:
        if exc.response is not None and exc.response.status_code in {401, 403}:
            print(
                "\n[HF Upload] Permission denied (401/403). For a HuggingFace Fine-Grained Token:\n"
                f"  1. Make sure repo '{args.repo_id}' exists on HuggingFace (or enable 'Create repositories').\n"
                "  2. In https://huggingface.co/settings/tokens -> Edit your fine-grained token ->\n"
                f"     Repositories -> select '{args.repo_id}' -> check 'Write access to contents/settings'.\n"
                "  3. Export HF_TOKEN=hf_... and re-run.\n"
            )
        raise


if __name__ == "__main__":
    main()
