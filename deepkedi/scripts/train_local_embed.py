"""Local ROCm/CUDA trainer for DeepKedi Image/Text Embedding Models (Phase 1).

Trains a standalone + VLM-ready SigLIP dual-encoder locally on AMD Radeon 890M
(15.4 GB VRAM) or CUDA GPUs. Supports:
  - Presets: ``tiny`` (~6M), ``nano`` (~33M), ``small`` (~76M), ``base`` (~155M)
  - Datasets: ``synthetic`` (zero-download sanity test), ``local`` (JSONL manifest),
    or ``hf`` (auto-caches HuggingFace image-text datasets locally on SSD)
  - Pure from-scratch SigLIP + MRL OR optional teacher distillation (online or
    zero-VRAM offline precomputed cache from SigLIP / SigLIP-2 / CLIP)
  - Optional read-only text embedding warm-start from a DeepKedi LLM checkpoint
  - GradCache for large effective contrastive batch sizes (256–512) in low VRAM
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Any

import torch
from torch.utils.data import DataLoader

from deepkedi.data.image_text import (
    FrozenHFTeacher,
    ImagePreprocessor,
    ImageTextCollator,
    LocalManifestImageTextDataset,
    SyntheticImageTextDataset,
    precompute_teacher_cache,
    precompute_teacher_cache_memmap,
    prepare_hf_image_text_cache,
)
from deepkedi.models.embeddings import (
    EMBED_PRESETS,
    DeepKediDualEncoder,
    build_embed_config,
    summarize_embed_presets,
)
from deepkedi.tokenizer import DeepKediTokenizer
from deepkedi.train.embed_trainer import (
    EmbedTrainConfig,
    run_embed_training,
    warmstart_text_embeddings_from_llm,
)
from deepkedi.train.rocm_utils import clear_gpu_memory, configure_rocm_env, get_device, resolve_dtype


def _default_tokenizer_dir() -> str:
    candidates = [
        Path("checkpoints/deepkedi_216m_s2/tokenizer"),
        Path("release/DeepKedi-216M-A98M-base"),
        Path("release/DeepKedi-404M-A149M-Base-Preview"),
        Path("data/fineweb_edu/tokenizer"),
    ]
    for c in candidates:
        if (c / "tokenizer.json").exists():
            return str(c)
    return "gpt2"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train DeepKedi Image/Text Dual-Encoder locally (SigLIP + MRL)")
    p.add_argument("--list-presets", action="store_true", help="Print preset table and exit")
    p.add_argument("--preset", type=str, default="small", choices=list(EMBED_PRESETS))
    p.add_argument("--image-size", type=int, default=None, help="Override preset image size (divisible by 16)")
    p.add_argument("--max-text-len", type=int, default=None, help="Override max caption token length")
    p.add_argument("--disable-mrl", action="store_true", help="Disable Matryoshka multi-dim supervision")

    # Tokenizer & optional read-only warm-start / Phase 1.5 high-res adaptation
    p.add_argument("--tokenizer-dir", type=str, default=None, help="Tokenizer dir or HF name (defaults to DeepKedi 32K)")
    p.add_argument(
        "--init-from",
        type=str,
        default=None,
        help="Optional pretrained DeepKediDualEncoder checkpoint dir, .safetensors file, or HF repo ID "
        "(e.g. edededdy/DeepKedi-Embed-Base-161M) for Phase 1.5 high-res adaptation with fresh optimizer/schedule",
    )
    p.add_argument(
        "--init-text-emb-from",
        type=str,
        default=None,
        help="Optional read-only DeepKedi LLM checkpoint dir/safetensors to warm-start text token embeddings",
    )

    # Dataset options
    p.add_argument("--dataset", type=str, default="synthetic", choices=["synthetic", "local", "hf", "mix"])
    p.add_argument("--mix-dir", type=str, default=None, help="Directory built by prepare_embed_datamix (auto-wires train/val/teacher_cache)")
    p.add_argument("--synth-train", type=int, default=2048, help="Synthetic train samples")
    p.add_argument("--synth-val", type=int, default=256, help="Synthetic val samples")
    p.add_argument("--train-manifest", type=str, default=None, help="Local train JSONL/JSON manifest")
    p.add_argument("--val-manifest", type=str, default=None, help="Local val JSONL/JSON manifest")
    p.add_argument("--image-root", type=str, default=None, help="Root folder for relative image paths")
    p.add_argument("--hf-dataset", type=str, default="jxie/flickr8k", help="HuggingFace dataset repo ID")
    p.add_argument("--hf-config", type=str, default=None, help="Optional HF dataset config name")
    p.add_argument("--hf-split", type=str, default="train", help="HF split to stream")
    p.add_argument("--image-col", type=str, default="image", help="Image column name in HF dataset")
    p.add_argument("--caption-col", type=str, default="caption_0", help="Caption column name in HF dataset")
    p.add_argument("--max-samples", type=int, default=10000, help="Max train samples to cache from HF")
    p.add_argument("--val-samples", type=int, default=500, help="Val samples to hold out from HF")
    p.add_argument("--cache-dir", type=str, default="data/image_text_cache", help="Local SSD cache dir for HF data")
    p.add_argument("--allow-hflip", action="store_true", help="Enable random horizontal flip augmentation")

    # Optional Teacher Distillation
    p.add_argument(
        "--teacher",
        type=str,
        default=None,
        help="Optional frozen HF teacher (e.g. google/siglip-base-patch16-224 or google/siglip2-base-patch16-224)",
    )
    p.add_argument(
        "--teacher-cache",
        type=str,
        default=None,
        help="Path to offline precomputed teacher embeddings (.safetensors) for zero-VRAM distillation",
    )
    p.add_argument(
        "--precompute-teacher-cache",
        action="store_true",
        help="If set with --teacher and --teacher-cache, precompute cache once then free teacher VRAM before training",
    )
    p.add_argument("--teacher-device", type=str, default=None, help="Device for online teacher (default: training device)")
    p.add_argument("--distill-weight", type=float, default=None, help="Distillation loss weight (default: 1.0 if teacher else 0.0)")
    p.add_argument("--distill-temp", type=float, default=0.02, help="Relational KL distillation temperature")
    p.add_argument("--distill-rel-weight", type=float, default=1.0, help="Relational similarity KL weight")
    p.add_argument("--distill-feat-weight", type=float, default=2.0, help="Feature cosine alignment weight")

    # Training hyperparameters
    p.add_argument("--output-dir", type=str, default="checkpoints/deepkedi_embed_small")
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--micro-batch-size", type=int, default=32)
    p.add_argument("--effective-batch-size", type=int, default=128)
    p.add_argument("--no-grad-cache", action="store_true", help="Disable GradCache (use standard micro-batch accum)")
    p.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "muon_adamw"])
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--muon-lr", type=float, default=1.0e-2)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--lr-schedule", type=str, default="cosine", choices=["cosine", "wsd"])
    p.add_argument("--warmup-steps", type=int, default=None)
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--eval-interval", type=int, default=100)
    p.add_argument("--eval-max-samples", type=int, default=1500)
    p.add_argument("--save-interval", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_presets:
        rows = summarize_embed_presets(vocab_size=32768)
        print(json.dumps(rows, indent=2))
        return

    configure_rocm_env(enable_experimental_sdpa=True)
    device = get_device()
    print(f"[DeepKedi Embed] Device: {device} | Preset: {args.preset} | Dataset: {args.dataset}", flush=True)

    tok_src = args.tokenizer_dir or _default_tokenizer_dir()
    tokenizer = DeepKediTokenizer.from_pretrained(tok_src)
    print(f"[DeepKedi Embed] Loaded tokenizer from {tok_src} (vocab_size={tokenizer.vocab_size})", flush=True)

    cfg = build_embed_config(
        preset=args.preset,
        vocab_size=tokenizer.vocab_size,
        image_size=args.image_size,
        max_text_len=args.max_text_len,
        pad_token_id=tokenizer.pad_id,
        enable_mrl=not args.disable_mrl,
    )
    model = DeepKediDualEncoder(cfg)

    if args.init_from:
        from safetensors.torch import load_file as load_safetensors

        init_path = Path(args.init_from)
        if init_path.is_dir():
            sf_path = init_path / "model.safetensors"
        elif init_path.is_file():
            sf_path = init_path
        else:
            from huggingface_hub import hf_hub_download

            sf_path = Path(hf_hub_download(repo_id=args.init_from, filename="model.safetensors"))
        state = load_safetensors(str(sf_path))
        model.load_state_dict(state, strict=True)
        print(
            f"[DeepKedi Embed] Initialized weights from --init-from {args.init_from} "
            f"(image_size={cfg.vision.image_size}, logit_scale={model.logit_scale.exp().item():.2f}, "
            f"logit_bias={model.logit_bias.item():.2f}, fresh optimizer/schedule)",
            flush=True,
        )
    elif args.init_text_emb_from:
        ws_info = warmstart_text_embeddings_from_llm(model, args.init_text_emb_from)
        print(f"[DeepKedi Embed] Warm-started text embeddings: {ws_info}", flush=True)

    train_tf = ImagePreprocessor(
        image_size=cfg.vision.image_size,
        mean=cfg.image_mean,
        std=cfg.image_std,
        train=True,
        crop_scale=(0.8, 1.0) if args.dataset != "synthetic" else (1.0, 1.0),
        hflip_prob=0.5 if args.allow_hflip else 0.0,
        color_jitter=0.08 if args.dataset != "synthetic" else 0.0,
    )
    val_tf = ImagePreprocessor(
        image_size=cfg.vision.image_size,
        mean=cfg.image_mean,
        std=cfg.image_std,
        train=False,
    )

    use_online_teacher = bool(args.teacher) and not bool(args.precompute_teacher_cache)
    need_raw = bool(args.teacher)

    # Build datasets
    train_manifest: Path | None = None
    val_manifest: Path | None = None
    image_root: Path | None = Path(args.image_root) if args.image_root else None

    if args.dataset == "hf":
        print(
            f"[DeepKedi Embed] Preparing local SSD cache for HF dataset {args.hf_dataset!r} -> {args.cache_dir}",
            flush=True,
        )
        train_manifest, val_manifest = prepare_hf_image_text_cache(
            dataset_name=args.hf_dataset,
            cache_dir=args.cache_dir,
            split=args.hf_split,
            config_name=args.hf_config,
            image_col=args.image_col,
            caption_col=args.caption_col,
            max_samples=args.max_samples,
            val_samples=args.val_samples,
            seed=args.seed,
        )
        image_root = Path(args.cache_dir)
    elif args.dataset == "mix":
        if not args.mix_dir:
            raise ValueError("--mix-dir is required when --dataset=mix")
        mdir = Path(args.mix_dir)
        train_manifest = mdir / "train_manifest.jsonl"
        val_manifest = mdir / "val_manifest.jsonl"
        image_root = mdir
        if not args.teacher_cache and (mdir / "teacher_cache" / "image_embeds.npy").exists():
            args.teacher_cache = str(mdir / "teacher_cache")
            print(f"[DeepKedi Embed] Auto-detected offline memmap teacher cache: {args.teacher_cache}", flush=True)
    elif args.dataset == "local":
        if not args.train_manifest:
            raise ValueError("--train-manifest is required when --dataset=local")
        train_manifest = Path(args.train_manifest)
        val_manifest = Path(args.val_manifest) if args.val_manifest else None

    # Optional offline teacher cache precomputation
    teacher: FrozenHFTeacher | None = None
    teacher_embed_dim: int | None = None
    teacher_cache_path = Path(args.teacher_cache) if args.teacher_cache else None

    if args.teacher and args.precompute_teacher_cache:
        if teacher_cache_path is None:
            teacher_cache_path = Path(args.output_dir) / "teacher_cache"
        is_ready = (
            (teacher_cache_path.is_dir() and (teacher_cache_path / "image_embeds.npy").exists())
            or (teacher_cache_path.is_file() and teacher_cache_path.exists())
        )
        if not is_ready:
            t_dev = torch.device(args.teacher_device) if args.teacher_device else device
            print(f"[DeepKedi Embed] Precomputing teacher cache ({args.teacher}) -> {teacher_cache_path}...", flush=True)
            t_obj = FrozenHFTeacher(args.teacher, device=t_dev, dtype=resolve_dtype(args.dtype, t_dev))
            teacher_embed_dim = t_obj.embed_dim
            if args.dataset == "synthetic":
                raw_ds = SyntheticImageTextDataset(
                    num_samples=args.synth_train,
                    image_size=cfg.vision.image_size,
                    seed=args.seed,
                    transform=val_tf,
                    return_raw=True,
                )
                if teacher_cache_path.suffix != ".safetensors":
                    teacher_cache_path = teacher_cache_path.with_suffix(".safetensors")
                precompute_teacher_cache(raw_ds, t_obj, teacher_cache_path, batch_size=max(32, args.micro_batch_size))
            else:
                assert train_manifest is not None
                unique_manifest = (
                    (Path(args.mix_dir) / "unique_train_manifest.jsonl")
                    if args.mix_dir and (Path(args.mix_dir) / "unique_train_manifest.jsonl").exists()
                    else train_manifest
                )
                precompute_teacher_cache_memmap(
                    manifest_path=unique_manifest,
                    teacher=t_obj,
                    cache_dir=teacher_cache_path,
                    image_root=image_root,
                    batch_size=max(32, args.micro_batch_size),
                    verbose=True,
                )
            del t_obj
            clear_gpu_memory()
            print(f"[DeepKedi Embed] Saved teacher cache -> {teacher_cache_path} (teacher freed from VRAM)", flush=True)
        use_online_teacher = False
        need_raw = False

    if use_online_teacher and args.teacher:
        t_dev = torch.device(args.teacher_device) if args.teacher_device else device
        print(f"[DeepKedi Embed] Loading online frozen teacher: {args.teacher} on {t_dev}", flush=True)
        teacher = FrozenHFTeacher(args.teacher, device=t_dev, dtype=resolve_dtype(args.dtype, t_dev))
        teacher_embed_dim = teacher.embed_dim

    if args.dataset == "synthetic":
        train_ds: Any = SyntheticImageTextDataset(
            num_samples=args.synth_train,
            image_size=cfg.vision.image_size,
            seed=args.seed,
            transform=train_tf,
            return_raw=need_raw,
        )
        val_ds: Any = SyntheticImageTextDataset(
            num_samples=args.synth_val,
            image_size=cfg.vision.image_size,
            seed=args.seed + 999,
            transform=val_tf,
            return_raw=False,
        )
    else:
        assert train_manifest is not None
        train_ds = LocalManifestImageTextDataset(
            manifest_path=train_manifest,
            image_root=image_root,
            transform=train_tf,
            teacher_cache_path=teacher_cache_path if (teacher_cache_path and teacher_cache_path.exists()) else None,
            return_raw=need_raw,
        )
        if getattr(train_ds, "teacher_embed_dim", None) is not None:
            teacher_embed_dim = int(train_ds.teacher_embed_dim)
        val_ds = (
            LocalManifestImageTextDataset(
                manifest_path=val_manifest,
                image_root=image_root,
                transform=val_tf,
                return_raw=False,
            )
            if val_manifest is not None and val_manifest.exists()
            else None
        )

    collator = ImageTextCollator(tokenizer=tokenizer, max_text_len=cfg.text.max_seq_len)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.micro_batch_size,
        shuffle=True,
        drop_last=len(train_ds) >= args.micro_batch_size,
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
        collate_fn=collator,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=args.micro_batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=args.num_workers,
            collate_fn=collator,
            pin_memory=(device.type == "cuda"),
        )
        if val_ds is not None
        else None
    )

    has_teacher = (teacher is not None) or (teacher_cache_path is not None and teacher_cache_path.exists())
    distill_w = args.distill_weight if args.distill_weight is not None else (1.0 if has_teacher else 0.0)

    train_cfg = EmbedTrainConfig(
        run_name=args.run_name or f"deepkedi-embed-{args.preset}",
        output_dir=args.output_dir,
        seed=args.seed,
        micro_batch_size=args.micro_batch_size,
        effective_batch_size=args.effective_batch_size,
        use_grad_cache=not args.no_grad_cache,
        epochs=args.epochs,
        max_steps=args.max_steps,
        optimizer=args.optimizer,
        learning_rate=args.lr,
        muon_lr=args.muon_lr,
        auto_init_logit_bias=not bool(args.init_from),
        weight_decay=args.weight_decay,
        lr_schedule=args.lr_schedule,
        warmup_steps=args.warmup_steps,
        distill_weight=distill_w,
        distill_temp=args.distill_temp,
        distill_rel_weight=args.distill_rel_weight,
        distill_feat_weight=args.distill_feat_weight,
        align_teacher_proj=bool(args.init_from),
        dtype=args.dtype,
        grad_checkpointing=args.grad_checkpointing,
        log_interval=args.log_interval,
        eval_interval=args.eval_interval,
        eval_max_samples=args.eval_max_samples,
        save_interval=args.save_interval,
        resume=args.resume,
    )

    # Save tokenizer alongside output_dir so checkpoints are self-contained
    out_tok_dir = Path(args.output_dir) / "tokenizer"
    if not out_tok_dir.exists():
        tokenizer.save(out_tok_dir)

    summary = run_embed_training(
        model=model,
        train_loader=train_loader,
        cfg=train_cfg,
        device=device,
        val_loader=val_loader,
        teacher=teacher,
        teacher_embed_dim=teacher_embed_dim,
        tokenizer_dir=out_tok_dir,
        verbose=True,
    )

    # Also copy tokenizer into checkpoint_final / checkpoint_best for one-path loading
    for sub in ("checkpoint_final", "checkpoint_best"):
        sub_dir = Path(args.output_dir) / sub
        if sub_dir.exists() and not (sub_dir / "tokenizer").exists():
            shutil.copytree(out_tok_dir, sub_dir / "tokenizer")

    print("\n=== Training Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
