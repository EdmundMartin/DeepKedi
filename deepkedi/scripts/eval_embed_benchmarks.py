"""Comprehensive Benchmark Suite for DeepKedi Image/Text Embedding Models.

Evaluates a standalone DeepKedi embedding checkpoint across:
  1. 3-Domain Held-Out Cross-Modal Retrieval + Matryoshka (MRL) Sweep:
     COCO-2017 (human_photo), DOCCI Test (spatial_comp), TextCaps (ocr_doc)
  2. Zero-Shot Image Classification (100% zero-overlap with 4-pillar train mix):
     CIFAR-10, CIFAR-100, STL-10, Oxford-IIIT Pets, Food-101, Flowers-102
  3. Cosine k-NN Vision Feature Probe (predicts Phase-2 VLM visual strength)

Usage (can be run against checkpoint_best while training is still running, or on CPU
with --device cpu so it never competes for VRAM with an active local training run!):

    python -m deepkedi.scripts.eval_embed_benchmarks ^
        --checkpoint checkpoints/deepkedi_embed_base_400k/checkpoint_best ^
        --tokenizer-dir checkpoints/deepkedi_embed_base_400k/tokenizer ^
        --mix-dir data/embed_4pillar_400k ^
        --zero-shot cifar10 cifar100 stl10 pets ^
        --max-zs-samples 2000 ^
        --device cpu
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader

from deepkedi.data.image_text import (
    ImagePreprocessor,
    ImageTextCollator,
    LocalManifestImageTextDataset,
)
from deepkedi.eval.retrieval import (
    DeepKediEmbedder,
    evaluate_dual_encoder_retrieval,
    evaluate_knn_probe,
    evaluate_zero_shot_classification,
)
from deepkedi.train.rocm_utils import configure_rocm_env, get_device


# Verified Parquet HuggingFace zero-shot image classification benchmarks
ZERO_SHOT_SPECS: dict[str, dict[str, Any]] = {
    "cifar10": {
        "repo": "uoft-cs/cifar10",
        "split": "test",
        "train_split": "train",
        "image_col": "img",
        "label_col": "label",
    },
    "cifar100": {
        "repo": "uoft-cs/cifar100",
        "split": "test",
        "train_split": "train",
        "image_col": "img",
        "label_col": "fine_label",
    },
    "stl10": {
        "repo": "tanganke/stl10",
        "split": "test",
        "train_split": "train",
        "image_col": "image",
        "label_col": "label",
    },
    "pets": {
        "repo": "timm/oxford-iiit-pet",
        "split": "test",
        "train_split": "train",
        "image_col": "image",
        "label_col": "label",
    },
    "food101": {
        "repo": "ethz/food101",
        "split": "validation",
        "train_split": "train",
        "image_col": "image",
        "label_col": "label",
    },
    "flowers102": {
        "repo": "nelorth/oxford-flowers",
        "split": "test",
        "train_split": "train",
        "image_col": "image",
        "label_col": "label",
    },
}


def _load_hf_cls_split(
    repo: str,
    split: str,
    image_col: str,
    label_col: str,
    max_samples: int | None = None,
) -> tuple[list[Any], list[int], list[str]]:
    from datasets import load_dataset

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    ds = load_dataset(repo, split=split, streaming=True)
    feat = ds.features[label_col]
    class_names = list(getattr(feat, "names", []))

    images: list[Any] = []
    labels: list[int] = []
    for row in ds:
        if max_samples is not None and max_samples > 0 and len(images) >= max_samples:
            break
        im = row.get(image_col)
        lb = row.get(label_col)
        if im is None or lb is None:
            continue
        images.append(im)
        labels.append(int(lb))

    if not class_names:
        n_c = max(labels, default=0) + 1
        class_names = [str(i) for i in range(n_c)]
    return images, labels, class_names


def _format_markdown_report(results: dict[str, Any]) -> str:
    lines: list[str] = [
        f"# DeepKedi Embedding Benchmark Report — `{results.get('model_name', 'model')}`",
        "",
        f"- **Checkpoint:** `{results.get('checkpoint')}`",
        f"- **Embed Dim:** `{results.get('embed_dim')}` | **MRL Dims:** `{results.get('mrl_dims')}`",
        "",
    ]

    ret = results.get("retrieval")
    if ret:
        lines.extend(
            [
                "## 1. Cross-Modal Retrieval (Held-Out 3-Domain Suite)",
                "",
                "| Split | Pairs | I2T R@1 | I2T R@5 | T2I R@1 | T2I R@5 | Mean R@1 | Cos Gap |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                f"| **Overall** | {int(ret.get('n_pairs', 0))} | {ret.get('i2t_r1', 0)*100:.1f}% | "
                f"{ret.get('i2t_r5', 0)*100:.1f}% | {ret.get('t2i_r1', 0)*100:.1f}% | "
                f"{ret.get('t2i_r5', 0)*100:.1f}% | **{ret.get('mean_r1', 0)*100:.1f}%** | "
                f"{ret.get('cos_gap', 0):.3f} |",
            ]
        )
        for dom, dm in (ret.get("by_domain") or {}).items():
            lines.append(
                f"| `{dom}` | {int(dm.get('n_pairs', 0))} | {dm.get('i2t_r1', 0)*100:.1f}% | "
                f"{dm.get('i2t_r5', 0)*100:.1f}% | {dm.get('t2i_r1', 0)*100:.1f}% | "
                f"{dm.get('t2i_r5', 0)*100:.1f}% | **{dm.get('mean_r1', 0)*100:.1f}%** | "
                f"{dm.get('cos_gap', 0):.3f} |"
            )
        if ret.get("mrl"):
            lines.extend(["", "### Matryoshka (MRL) Dimension Sweep", "", "| Dim | I2T R@1 | T2I R@1 | Mean R@1 | Cos Gap |", "| ---: | ---: | ---: | ---: | ---: |"])
            for dim_k, mm in ret["mrl"].items():
                lines.append(
                    f"| `{dim_k}` | {mm['i2t_r1']*100:.1f}% | {mm['t2i_r1']*100:.1f}% | "
                    f"**{mm['mean_r1']*100:.1f}%** | {mm['cos_gap']:.3f} |"
                )
        lines.append("")

    zs = results.get("zero_shot")
    if zs:
        lines.extend(
            [
                "## 2. Zero-Shot Image Classification",
                "",
                "| Benchmark | Samples | Classes | Top-1 | Top-5 |",
                "| :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for name, m in zs.items():
            if "error" in m:
                lines.append(f"| `{name}` | - | - | ERROR: {m['error']} | - |")
            else:
                lines.append(
                    f"| `{name}` | {int(m['n_samples'])} | {int(m['n_classes'])} | "
                    f"**{m['top1']*100:.1f}%** | {m['top5']*100:.1f}% |"
                )
        lines.append("")

    knn = results.get("knn_probe")
    if knn:
        lines.extend(
            [
                "## 3. Vision Backbone Cosine k-NN Probe",
                "",
                "| Benchmark | Train | Test | k | k-NN Top-1 |",
                "| :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for name, m in knn.items():
            lines.append(
                f"| `{name}` | {int(m['n_train'])} | {int(m['n_test'])} | {int(m['k'])} | **{m['knn_top1']*100:.1f}%** |"
            )
        lines.append("")

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark DeepKedi Image/Text Embedding Checkpoints")
    p.add_argument("--checkpoint", type=str, required=True, help="Checkpoint directory (e.g. checkpoint_best)")
    p.add_argument("--tokenizer-dir", type=str, default=None, help="Tokenizer dir (defaults to checkpoint/tokenizer or parent/tokenizer)")
    p.add_argument("--mix-dir", type=str, default=None, help="4-pillar mix dir containing val_manifest.jsonl")
    p.add_argument(
        "--zero-shot",
        nargs="*",
        default=["cifar10", "cifar100", "stl10", "pets"],
        choices=list(ZERO_SHOT_SPECS.keys()),
        help="Zero-shot classification benchmarks to run",
    )
    p.add_argument("--max-zs-samples", type=int, default=2000, help="Max eval samples per zero-shot benchmark (0 = full split)")
    p.add_argument("--knn-probe", nargs="*", default=[], choices=list(ZERO_SHOT_SPECS.keys()), help="Optional k-NN vision probes")
    p.add_argument("--max-knn-train", type=int, default=4000, help="Max train reference images for k-NN probe")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--dim", type=int, default=None, help="Optional MRL truncated dim for zero-shot / k-NN")
    p.add_argument("--device", type=str, default=None, help="Device ('cuda' or 'cpu'; use 'cpu' to eval alongside active GPU training)")
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--output-json", type=str, default=None)
    p.add_argument("--output-md", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    configure_rocm_env(enable_experimental_sdpa=True)
    device = get_device() if args.device is None else args.device

    ckpt_dir = Path(args.checkpoint)
    tok_dir = args.tokenizer_dir
    if tok_dir is None:
        if (ckpt_dir / "tokenizer").exists():
            tok_dir = str(ckpt_dir / "tokenizer")
        elif (ckpt_dir.parent / "tokenizer").exists():
            tok_dir = str(ckpt_dir.parent / "tokenizer")

    embedder = DeepKediEmbedder.from_pretrained(
        ckpt_dir=ckpt_dir,
        tokenizer_dir=tok_dir,
        device=device,
        dtype_name=args.dtype,
    )
    cfg = embedder.model.cfg
    results: dict[str, Any] = {
        "model_name": cfg.name,
        "checkpoint": str(ckpt_dir),
        "embed_dim": cfg.embed_dim,
        "mrl_dims": cfg.mrl_dims,
        "eval_dim": args.dim or cfg.embed_dim,
    }

    # 1. Held-out 3-domain retrieval + MRL
    if args.mix_dir:
        mdir = Path(args.mix_dir)
        val_manifest = mdir / "val_manifest.jsonl"
        if val_manifest.exists():
            print(f"[Bench] Running 3-domain retrieval + MRL on {val_manifest}...", flush=True)
            tf = ImagePreprocessor(
                image_size=cfg.vision.image_size,
                mean=cfg.image_mean,
                std=cfg.image_std,
                train=False,
            )
            ds = LocalManifestImageTextDataset(val_manifest, image_root=mdir, transform=tf)
            loader = DataLoader(
                ds,
                batch_size=args.batch_size,
                shuffle=False,
                collate_fn=ImageTextCollator(embedder.tokenizer, max_text_len=cfg.text.max_seq_len),
            )
            results["retrieval"] = evaluate_dual_encoder_retrieval(
                embedder.model,
                loader,
                device=embedder.device,
                dtype_name=args.dtype,
                eval_mrl=True,
            )

    # 2. Zero-shot image classification
    if args.zero_shot:
        zs_results: dict[str, Any] = {}
        max_n = args.max_zs_samples if args.max_zs_samples > 0 else None
        for name in args.zero_shot:
            spec = ZERO_SHOT_SPECS[name]
            print(f"[Bench] Zero-shot {name} ({spec['repo']} [{spec['split']}])...", flush=True)
            try:
                imgs, lbs, cls_names = _load_hf_cls_split(
                    spec["repo"], spec["split"], spec["image_col"], spec["label_col"], max_samples=max_n
                )
                zs_results[name] = evaluate_zero_shot_classification(
                    embedder, imgs, lbs, cls_names, batch_size=args.batch_size, dim=args.dim
                )
                print(
                    f"  -> {name}: Top-1={zs_results[name]['top1']*100:.1f}% | "
                    f"Top-5={zs_results[name]['top5']*100:.1f}% (n={int(zs_results[name]['n_samples'])})",
                    flush=True,
                )
            except Exception as e:
                zs_results[name] = {"error": f"{type(e).__name__}: {e}"}
                print(f"  -> {name} FAILED: {e}", flush=True)
        results["zero_shot"] = zs_results

    # 3. Vision k-NN probe
    if args.knn_probe:
        knn_results: dict[str, Any] = {}
        max_te = args.max_zs_samples if args.max_zs_samples > 0 else None
        for name in args.knn_probe:
            spec = ZERO_SHOT_SPECS[name]
            print(f"[Bench] k-NN vision probe on {name}...", flush=True)
            tr_imgs, tr_lbs, _ = _load_hf_cls_split(
                spec["repo"], spec["train_split"], spec["image_col"], spec["label_col"], max_samples=args.max_knn_train
            )
            te_imgs, te_lbs, _ = _load_hf_cls_split(
                spec["repo"], spec["split"], spec["image_col"], spec["label_col"], max_samples=max_te
            )
            tr_emb = embedder.encode_images(tr_imgs, batch_size=args.batch_size, dim=args.dim, normalize=True)
            te_emb = embedder.encode_images(te_imgs, batch_size=args.batch_size, dim=args.dim, normalize=True)
            knn_results[name] = evaluate_knn_probe(tr_emb, tr_lbs, te_emb, te_lbs, k=20)
            print(f"  -> {name} k-NN Top-1={knn_results[name]['knn_top1']*100:.1f}%", flush=True)
        results["knn_probe"] = knn_results

    md = _format_markdown_report(results)
    print("\n" + md, flush=True)

    out_json = Path(args.output_json) if args.output_json else (ckpt_dir / "benchmark_results.json")
    out_md = Path(args.output_md) if args.output_md else (ckpt_dir / "BENCHMARKS.md")
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    out_md.write_text(md + "\n", encoding="utf-8")
    print(f"\n[Bench] Saved JSON -> {out_json} and Markdown -> {out_md}", flush=True)


if __name__ == "__main__":
    main()
