"""Prepare the 4-Pillar Multimodal Dataset Mix + Resumable SigLIP-2 Offline Teacher Cache.

Usage:
    # Preview Milestone 2 (400K) breakdown & disk/cache size estimates:
    python -m deepkedi.scripts.prepare_embed_datamix --preset milestone2_400k --summary

    # Download Milestone 2 (400K) 4-pillar mix + precompute SigLIP-2 So400m cache (resumable!):
    python -m deepkedi.scripts.prepare_embed_datamix --preset milestone2_400k --output-dir data/embed_4pillar_400k
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from deepkedi.data.embed_datamix import (
    EMBED_MIX_PRESETS,
    build_4pillar_embed_datamix,
    summarize_embed_mix,
)
from deepkedi.data.image_text import FrozenHFTeacher, precompute_teacher_cache_memmap
from deepkedi.train.rocm_utils import clear_gpu_memory, configure_rocm_env, get_device, resolve_dtype


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build DeepKedi 4-Pillar Image/Text Mix + Offline SigLIP-2 Teacher Cache")
    p.add_argument("--preset", type=str, default="milestone2_400k", choices=list(EMBED_MIX_PRESETS.keys()))
    p.add_argument("--summary", action="store_true", help="Print mix breakdown and exit without downloading")
    p.add_argument("--output-dir", type=str, default=None, help="Output directory (defaults to data/embed_4pillar_<preset>)")
    p.add_argument(
        "--image-max-side",
        type=int,
        default=None,
        help="Resize images longer side to this max px (auto: 1024 for highres_100k, 384 otherwise)",
    )
    p.add_argument(
        "--storage-format",
        type=str,
        default="auto",
        choices=["auto", "pack", "jpeg"],
        help="Image storage format: 'pack' (zero-unpack sharded .bin packs) or 'jpeg' (loose files). Default: auto",
    )
    p.add_argument("--pack-shard-mb", type=int, default=512, help="Target max size in MB per binary .bin pack shard")
    p.add_argument("--jpeg-quality", type=int, default=88)
    p.add_argument("--seed", type=int, default=42)

    # Offline teacher cache (SigLIP-2 So400m by default; auto-selects 512 teacher for highres_100k)
    p.add_argument(
        "--teacher",
        type=str,
        default=None,
        help="Frozen HF teacher model for offline memmap embedding cache (auto: siglip2-so400m-patch16-512 for highres_100k)",
    )
    p.add_argument("--skip-teacher-cache", action="store_true", help="Only build image/caption manifests, skip teacher caching")
    p.add_argument(
        "--teacher-cache-only",
        action="store_true",
        help="Skip dataset streaming and only build/resume teacher_cache from existing unique_train_manifest.jsonl",
    )
    p.add_argument("--teacher-batch-size", type=int, default=64)
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--push-repo", type=str, default=None, help="Optional HF dataset repo to upload the built pack folder to")
    p.add_argument("--push-subdir", type=str, default=None, help="Subdirectory inside --push-repo (default: output folder name)")
    return p.parse_args()


def _push_pack_folder(out_dir: Path, repo_id: str, subdir: str) -> None:
    import os
    from huggingface_hub import HfApi

    env_path = Path(".env")
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#") and "=" in s:
                k, v = s.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    token = os.environ.get("DK_HF_TOKEN") or os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    print(f"\n[Push DataMix] Uploading {out_dir} -> hf://datasets/{repo_id}/{subdir} ...", flush=True)
    api.upload_folder(
        folder_path=str(out_dir),
        repo_id=repo_id,
        repo_type="dataset",
        path_in_repo=subdir,
        ignore_patterns=["sources/*", "sources/**", "*.tmp"],
        commit_message=f"Upload {subdir} binary-packed image/text mix",
    )
    print(f"[Push DataMix] Done! https://huggingface.co/datasets/{repo_id}/tree/main/{subdir}", flush=True)


def main() -> None:
    args = parse_args()
    if args.summary:
        print(json.dumps(summarize_embed_mix(args.preset), indent=2))
        return

    is_highres = args.preset == "highres_100k"
    uses_pack_default = args.preset in {"highres_100k", "scale_1m"}
    image_max_side = args.image_max_side if args.image_max_side is not None else (1024 if is_highres else 384)
    storage_format = ("pack" if uses_pack_default else "jpeg") if args.storage_format == "auto" else args.storage_format
    teacher_name = (
        args.teacher
        if args.teacher is not None
        else ("google/siglip2-so400m-patch16-512" if is_highres else "google/siglip2-so400m-patch16-256")
    )

    out_dir = Path(args.output_dir or (f"data/embed_{args.preset}" if uses_pack_default else f"data/embed_4pillar_{args.preset}"))
    if args.teacher_cache_only:
        unique_manifest = out_dir / "unique_train_manifest.jsonl"
        if not unique_manifest.exists():
            unique_manifest = out_dir / "train_manifest.jsonl"
        if not unique_manifest.exists():
            raise FileNotFoundError(f"--teacher-cache-only requires existing manifest in {out_dir}")
        summary_path = out_dir / "mix_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        summary["unique_train_manifest"] = str(unique_manifest)
    else:
        summary = build_4pillar_embed_datamix(
            output_dir=out_dir,
            preset=args.preset,
            image_max_side=image_max_side,
            jpeg_quality=args.jpeg_quality,
            storage_format=storage_format,  # type: ignore[arg-type]
            pack_shard_mb=args.pack_shard_mb,
            seed=args.seed,
            verbose=True,
        )

    if not args.skip_teacher_cache and teacher_name:
        configure_rocm_env(enable_experimental_sdpa=True)
        device = get_device()
        cache_dir = out_dir / "teacher_cache"
        print(f"\n[Prepare DataMix] Loading frozen teacher {teacher_name!r} on {device}...", flush=True)
        teacher = FrozenHFTeacher(
            teacher_name,
            device=device,
            dtype=resolve_dtype(args.dtype, device),
        )
        precompute_teacher_cache_memmap(
            manifest_path=summary["unique_train_manifest"],
            teacher=teacher,
            cache_dir=cache_dir,
            image_root=out_dir,
            batch_size=args.teacher_batch_size,
            verbose=True,
        )
        del teacher
        clear_gpu_memory()
        summary["teacher_cache_dir"] = str(cache_dir)
        summary["teacher_model"] = teacher_name
        (out_dir / "mix_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.push_repo:
        subdir = args.push_subdir or out_dir.name
        _push_pack_folder(out_dir, args.push_repo, subdir)

    print("\n=== 4-Pillar DataMix Ready ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
