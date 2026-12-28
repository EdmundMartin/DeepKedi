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
    p.add_argument("--image-max-side", type=int, default=384, help="Resize images longer side to this max px before saving JPEG")
    p.add_argument("--jpeg-quality", type=int, default=90)
    p.add_argument("--seed", type=int, default=42)

    # Offline teacher cache (SigLIP-2 So400m by default!)
    p.add_argument(
        "--teacher",
        type=str,
        default="google/siglip2-so400m-patch16-256",
        help="Frozen HF teacher model for offline memmap embedding cache",
    )
    p.add_argument("--skip-teacher-cache", action="store_true", help="Only build image/caption manifests, skip teacher caching")
    p.add_argument("--teacher-batch-size", type=int, default=64)
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.summary:
        print(json.dumps(summarize_embed_mix(args.preset), indent=2))
        return

    out_dir = Path(args.output_dir or f"data/embed_4pillar_{args.preset}")
    summary = build_4pillar_embed_datamix(
        output_dir=out_dir,
        preset=args.preset,
        image_max_side=args.image_max_side,
        jpeg_quality=args.jpeg_quality,
        seed=args.seed,
        verbose=True,
    )

    if not args.skip_teacher_cache and args.teacher:
        configure_rocm_env(enable_experimental_sdpa=True)
        device = get_device()
        cache_dir = out_dir / "teacher_cache"
        print(f"\n[Prepare DataMix] Loading frozen teacher {args.teacher!r} on {device}...", flush=True)
        teacher = FrozenHFTeacher(
            args.teacher,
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
        summary["teacher_model"] = args.teacher
        (out_dir / "mix_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== 4-Pillar DataMix Ready ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
