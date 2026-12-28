"""Evaluate or query a trained DeepKedi Image/Text Dual-Encoder checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from torch.utils.data import DataLoader

from deepkedi.data.image_text import (
    ImagePreprocessor,
    ImageTextCollator,
    LocalManifestImageTextDataset,
    SyntheticImageTextDataset,
)
from deepkedi.eval.retrieval import DeepKediEmbedder, evaluate_dual_encoder_retrieval
from deepkedi.train.rocm_utils import configure_rocm_env, get_device


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate or query a DeepKedi Image/Text embedding checkpoint")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to saved embed checkpoint dir")
    p.add_argument("--tokenizer-dir", type=str, default=None, help="Optional tokenizer dir (defaults to checkpoint/tokenizer)")
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--dim", type=int, default=None, help="Optional MRL truncated embedding dimension")

    # Mode 1: Dataset retrieval eval
    p.add_argument("--val-manifest", type=str, default=None, help="Evaluate retrieval on a local JSONL manifest")
    p.add_argument("--image-root", type=str, default=None)
    p.add_argument("--synthetic-val", type=int, default=0, help="If >0, evaluate on N synthetic samples")
    p.add_argument("--batch-size", type=int, default=32)

    # Mode 2: Direct image-text similarity scoring + VLM feature check
    p.add_argument("--images", nargs="*", default=None, help="Image file paths to encode")
    p.add_argument("--texts", nargs="*", default=None, help="Text queries to encode")
    p.add_argument("--sigmoid", action="store_true", help="Output SigLIP calibrated probabilities instead of raw cosine")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    configure_rocm_env(enable_experimental_sdpa=True)
    device = get_device()

    embedder = DeepKediEmbedder.from_pretrained(
        ckpt_dir=args.checkpoint,
        tokenizer_dir=args.tokenizer_dir,
        device=device,
        dtype_name=args.dtype,
    )
    cfg = embedder.model.cfg

    if args.val_manifest or args.synthetic_val > 0:
        tf = ImagePreprocessor(
            image_size=cfg.vision.image_size,
            mean=cfg.image_mean,
            std=cfg.image_std,
            train=False,
        )
        if args.val_manifest:
            ds = LocalManifestImageTextDataset(
                manifest_path=args.val_manifest,
                image_root=args.image_root,
                transform=tf,
            )
        else:
            ds = SyntheticImageTextDataset(
                num_samples=args.synthetic_val,
                image_size=cfg.vision.image_size,
                seed=1041,
                transform=tf,
            )
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=ImageTextCollator(embedder.tokenizer, max_text_len=cfg.text.max_seq_len),
        )
        metrics = evaluate_dual_encoder_retrieval(
            embedder.model, loader, device=device, dtype_name=args.dtype, eval_mrl=True
        )
        print(json.dumps(metrics, indent=2))

    if args.images and args.texts:
        scores = embedder.similarity(
            args.images, args.texts, dim=args.dim, apply_siglip_sigmoid=args.sigmoid
        )
        vlm_feats, grid = embedder.extract_vlm_features(args.images)
        print(f"VLM spatial features: shape={tuple(vlm_feats.shape)}, grid={grid}")
        metric_name = "SigLIP prob" if args.sigmoid else "Cosine"
        for i, img_p in enumerate(args.images):
            print(f"\nImage: {Path(img_p).name}")
            order = scores[i].argsort(descending=True).tolist()
            for j in order:
                print(f"  {metric_name}={scores[i, j].item():+.4f} | {args.texts[j]}")


if __name__ == "__main__":
    main()
