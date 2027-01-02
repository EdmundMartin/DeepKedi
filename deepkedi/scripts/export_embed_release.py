"""Package a trained DeepKedi Dual-Encoder checkpoint into a standalone Hugging Face release.

Creates a self-contained release folder (e.g. ``release/DeepKedi-Embed-Base-161M/``)
matching DeepKedi's release conventions:
  - ``model.safetensors`` (unmodified master weights, zero conversion)
  - ``config.json`` + ``configuration_deepkedi_embed.py`` + ``modeling_deepkedi_embed.py``
    for ``AutoModel.from_pretrained(..., trust_remote_code=True)``
  - ``embed_config.json`` + ``meta.json`` for native ``DeepKediEmbedder`` / ``load_embed_checkpoint``
  - ``tokenizer.json`` + ``tokenizer_config.json``
  - ``BENCHMARKS.md`` + ``benchmark_results.json``
  - ``deep_kedi.jpg`` + supersampled PNG benchmark charts in ``assets/``
  - ``README.md`` (full Hugging Face Model Card generated from measured artifacts)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
from typing import Any

from PIL import Image, ImageDraw, ImageFont


# ----------------------------------------------------------------------
# Crisp 2x Supersampled Pillow Chart Renderer (Zero matplotlib dependency)
# ----------------------------------------------------------------------

BG = (13, 17, 23)
PANEL = (22, 27, 34)
GRID = (48, 54, 61)
BORDER = (60, 68, 77)
TEXT = (230, 237, 243)
MUTED = (139, 148, 158)
CYAN = (56, 189, 248)
EMERALD = (52, 211, 153)
AMBER = (251, 191, 36)
ROSE = (251, 113, 133)
VIOLET = (167, 139, 250)
SLATE_BAR = (71, 85, 105)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: Any) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def _draw_rounded_rect(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    radius: int,
    fill: tuple[int, int, int],
    outline: tuple[int, int, int] | None = None,
    width: int = 2,
) -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def render_training_progression_chart(
    eval_points: list[dict[str, Any]],
    out_path: Path,
    subtitle: str | None = None,
    x_label: str = "Optimizer Steps",
) -> None:
    """Render held-out retrieval R@1 progression curve."""
    s = 2  # 2x supersampling for clean antialiasing
    w, h = 960 * s, 500 * s
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)

    f_title = _load_font(22 * s, bold=True)
    f_sub = _load_font(13 * s, bold=False)
    f_label = _load_font(12 * s, bold=False)
    f_bold = _load_font(12 * s, bold=True)

    max_step = max((int(p["step"]) for p in eval_points), default=20000)
    title_str = "DeepKedi-Embed-Base-161M-512 — High-Res Retrieval Progression" if max_step <= 5000 else "DeepKedi-Embed-Base-161M — Retrieval Progression"
    draw.text((36 * s, 22 * s), title_str, fill=TEXT, font=f_title)
    draw.text(
        (36 * s, 52 * s),
        subtitle or f"Held-out validation Mean R@1 (%) across {max_step:,} steps (SigLIP-2-SO400M distillation)",
        fill=MUTED,
        font=f_sub,
    )

    px0, py0, px1, py1 = 84 * s, 108 * s, 864 * s, 424 * s
    _draw_rounded_rect(draw, (px0, py0, px1, py1), radius=10 * s, fill=PANEL, outline=BORDER, width=s)

    max_val = max(
        (100.0 * (p.get("docci_r1") or p["mean_r1"]) for p in eval_points),
        default=45.0,
    )
    if max_val > 50.0:
        y_max, y_step = 64.0, 8
    elif max_val > 42.0:
        y_max, y_step = 56.0, 8
    else:
        y_max, y_step = 48.0, 8

    # Horizontal grid + y ticks
    for pct in range(0, int(y_max) + 1, y_step):
        yy = int(py1 - (pct / y_max) * (py1 - py0))
        draw.line([(px0, yy), (px1, yy)], fill=GRID, width=s)
        lbl = f"{pct}%"
        tw, th = _text_size(draw, lbl, f_label)
        draw.text((px0 - tw - 12 * s, yy - th // 2), lbl, fill=MUTED, font=f_label)

    # Vertical grid + x ticks
    tick_step = 500 if max_step <= 5000 else 4000
    x_ticks = list(range(0, max_step, tick_step))
    if not x_ticks or (max_step - x_ticks[-1]) > tick_step * 0.35:
        x_ticks.append(max_step)
    else:
        x_ticks[-1] = max_step
    for st in x_ticks:
        xx = int(px0 + (st / max_step) * (px1 - px0))
        draw.line([(xx, py0), (xx, py1)], fill=GRID, width=s)
        if max_step <= 5000:
            lbl = f"{st:,}"
        else:
            lbl = f"{st // 1000}k" if st % 1000 == 0 else f"{st/1000:.1f}k"
        tw, _ = _text_size(draw, lbl, f_label)
        draw.text((xx - tw // 2, py1 + 12 * s), lbl, fill=MUTED, font=f_label)

    tw_x, _ = _text_size(draw, x_label, f_bold)
    draw.text(((px0 + px1) // 2 - tw_x // 2, py1 + 38 * s), x_label, fill=MUTED, font=f_bold)

    def _xy(step: float, val_pct: float) -> tuple[int, int]:
        x = int(px0 + (step / max_step) * (px1 - px0))
        y = int(py1 - (min(val_pct, y_max) / y_max) * (py1 - py0))
        return x, y

    series = [
        ("DOCCI Spatial (500)", EMERALD, lambda p: 100.0 * p["docci_r1"]),
        ("COCO Human Photo (500)", AMBER, lambda p: 100.0 * p["coco_r1"]),
        ("Overall Mean R@1 (1,500)", CYAN, lambda p: 100.0 * p["mean_r1"]),
        ("TextCaps OCR (500)", ROSE, lambda p: 100.0 * p["ocr_r1"]),
    ]

    end_labels: list[tuple[int, str, tuple[int, int, int]]] = []
    for name, color, getter in series:
        pts = [_xy(p["step"], getter(p)) for p in eval_points if getter(p) is not None]
        if len(pts) >= 2:
            draw.line(pts, fill=color, width=3 * s, joint="curve")
        for idx, (x, y) in enumerate(pts):
            if idx == len(pts) - 1 or idx % 4 == 0:
                r = 4 * s if idx == len(pts) - 1 else 2 * s
                draw.ellipse((x - r, y - r, x + r, y + r), fill=color)
        if pts:
            _, ly = pts[-1]
            val = getter(eval_points[-1])
            end_labels.append((ly, f"{val:.1f}%", color))

    # De-conflict any overlapping right-margin labels (e.g. COCO & Overall finishing near 27.2%)
    end_labels.sort(key=lambda item: item[0])
    min_gap = 18 * s
    placed_ys: list[int] = []
    for ly, lbl, color in end_labels:
        y_draw = ly
        if placed_ys and (y_draw - placed_ys[-1]) < min_gap:
            y_draw = placed_ys[-1] + min_gap
        placed_ys.append(y_draw)
        _, th = _text_size(draw, lbl, f_bold)
        draw.text((px1 + 12 * s, y_draw - th // 2), lbl, fill=color, font=f_bold)

    # Legend bar above chart
    lx = px0
    ly = 80 * s
    for name, color, _ in series:
        draw.line([(lx, ly + 8 * s), (lx + 22 * s, ly + 8 * s)], fill=color, width=4 * s)
        draw.text((lx + 28 * s, ly), name, fill=TEXT, font=f_label)
        tw, _ = _text_size(draw, name, f_label)
        lx += tw + 52 * s

    out = img.resize((w // s, h // s), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path)


def render_domain_and_mrl_chart(
    bench: dict[str, Any],
    out_path: Path,
) -> None:
    """Render side-by-side Domain Retrieval (R@1/R@5) and Matryoshka Dimension Retention."""
    s = 2
    w, h = 960 * s, 470 * s
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)

    f_title = _load_font(20 * s, bold=True)
    f_sub = _load_font(12 * s, bold=False)
    f_h2 = _load_font(15 * s, bold=True)
    f_label = _load_font(12 * s, bold=False)
    f_bold = _load_font(12 * s, bold=True)

    draw.text((32 * s, 20 * s), "Held-Out Retrieval by Domain & Matryoshka (MRL) Truncation", fill=TEXT, font=f_title)
    draw.text(
        (32 * s, 48 * s),
        "Evaluated on 1,500 held-out image-caption pairs (500 COCO, 500 DOCCI, 500 TextCaps; random R@1 = 0.07% overall / 0.2% per domain)",
        fill=MUTED,
        font=f_sub,
    )

    # Left panel: Domain R@1 and R@5
    lp = (32 * s, 84 * s, 540 * s, 438 * s)
    _draw_rounded_rect(draw, lp, radius=10 * s, fill=PANEL, outline=BORDER, width=s)
    draw.text((lp[0] + 18 * s, lp[1] + 14 * s), "Retrieval Recall (I2T/T2I Mean, %)", fill=TEXT, font=f_h2)

    # Legend left
    draw.rectangle((lp[0] + 310 * s, lp[1] + 18 * s, lp[0] + 324 * s, lp[1] + 30 * s), fill=CYAN)
    draw.text((lp[0] + 330 * s, lp[1] + 15 * s), "R@1", fill=TEXT, font=f_label)
    draw.rectangle((lp[0] + 382 * s, lp[1] + 18 * s, lp[0] + 396 * s, lp[1] + 30 * s), fill=VIOLET)
    draw.text((lp[0] + 402 * s, lp[1] + 15 * s), "R@5", fill=TEXT, font=f_label)

    ret = bench["retrieval"]
    by_dom = ret.get("by_domain", {})
    rows = [
        ("DOCCI Spatial", by_dom["spatial_comp"]),
        ("COCO Photo", by_dom["human_photo"]),
        ("Overall (1,500)", ret),
        ("TextCaps OCR", by_dom["ocr_doc"]),
    ]

    bar_x0 = lp[0] + 140 * s
    bar_x1 = lp[2] - 66 * s
    max_bar = 92.0
    for pct in [0, 20, 40, 60, 80]:
        gx = int(bar_x0 + (pct / max_bar) * (bar_x1 - bar_x0))
        draw.line([(gx, lp[1] + 54 * s), (gx, lp[3] - 32 * s)], fill=GRID, width=s)
        lbl = f"{pct}%"
        tw, _ = _text_size(draw, lbl, f_label)
        draw.text((gx - tw // 2, lp[3] - 24 * s), lbl, fill=MUTED, font=f_label)

    row_y = lp[1] + 68 * s
    row_step = 70 * s
    for title, d in rows:
        r1 = 50.0 * (d["i2t_r1"] + d["t2i_r1"])
        r5 = 50.0 * (d["i2t_r5"] + d["t2i_r5"])
        draw.text((lp[0] + 18 * s, row_y + 12 * s), title, fill=TEXT, font=f_bold)

        w1 = int((r1 / max_bar) * (bar_x1 - bar_x0))
        w5 = int((r5 / max_bar) * (bar_x1 - bar_x0))
        _draw_rounded_rect(draw, (bar_x0, row_y, bar_x0 + max(w1, 4 * s), row_y + 20 * s), 4 * s, CYAN)
        draw.text((bar_x0 + w1 + 8 * s, row_y + 2 * s), f"{r1:.1f}%", fill=CYAN, font=f_bold)

        _draw_rounded_rect(draw, (bar_x0, row_y + 25 * s, bar_x0 + max(w5, 4 * s), row_y + 45 * s), 4 * s, VIOLET)
        draw.text((bar_x0 + w5 + 8 * s, row_y + 27 * s), f"{r5:.1f}%", fill=VIOLET, font=f_bold)
        row_y += row_step

    # Right panel: MRL dimension retention
    rp = (560 * s, 84 * s, 928 * s, 438 * s)
    _draw_rounded_rect(draw, rp, radius=10 * s, fill=PANEL, outline=BORDER, width=s)
    draw.text((rp[0] + 18 * s, rp[1] + 14 * s), "Matryoshka (MRL) Retention", fill=TEXT, font=f_h2)

    mrl = ret.get("mrl", {})
    dims = sorted((int(k) for k in mrl.keys()))
    full_r1 = 100.0 * mrl[str(dims[-1])]["mean_r1"] if dims else 24.6
    r1_128 = 100.0 * mrl[str(dims[0])]["mean_r1"] if dims else 24.1
    ret_128 = 100.0 * r1_128 / max(full_r1, 1e-6)
    draw.text(
        (rp[0] + 18 * s, rp[1] + 38 * s),
        f"{ret_128:.1f}% of {dims[-1]}-dim quality at 6× smaller size",
        fill=EMERALD,
        font=f_sub,
    )

    gx0, gy0, gx1, gy1 = rp[0] + 54 * s, rp[1] + 74 * s, rp[2] - 24 * s, rp[3] - 66 * s
    max_m = max((100.0 * mrl[str(d)]["mean_r1"] for d in dims), default=25.0)
    y_max_m = 40.0 if max_m > 30.0 else (35.0 if max_m > 26.0 else 30.0)
    y_ticks_m = [0, 10, 20, 30, 40] if y_max_m >= 40.0 else [0, 10, 20, 30]
    for pct in y_ticks_m:
        yy = int(gy1 - (pct / y_max_m) * (gy1 - gy0))
        draw.line([(gx0, yy), (gx1, yy)], fill=GRID, width=s)
        lbl = f"{pct}%"
        tw, th = _text_size(draw, lbl, f_label)
        draw.text((gx0 - tw - 8 * s, yy - th // 2), lbl, fill=MUTED, font=f_label)

    n = len(dims)
    slot = (gx1 - gx0) / max(n, 1)
    bar_w = int(slot * 0.56)
    colors = [EMERALD, CYAN, VIOLET, AMBER]
    for i, dim in enumerate(dims):
        val = 100.0 * mrl[str(dim)]["mean_r1"]
        pct_ret = 100.0 * val / max(full_r1, 1e-6)
        cx = int(gx0 + (i + 0.5) * slot)
        bh = int((val / y_max_m) * (gy1 - gy0))
        col = colors[i % len(colors)]
        _draw_rounded_rect(draw, (cx - bar_w // 2, gy1 - bh, cx + bar_w // 2, gy1), 6 * s, col)

        v_lbl = f"{val:.1f}%"
        tw, _ = _text_size(draw, v_lbl, f_bold)
        draw.text((cx - tw // 2, gy1 - bh - 22 * s), v_lbl, fill=col, font=f_bold)

        d_lbl = f"{dim}d"
        tw, _ = _text_size(draw, d_lbl, f_bold)
        draw.text((cx - tw // 2, gy1 + 10 * s), d_lbl, fill=TEXT, font=f_bold)

        r_lbl = f"({pct_ret:.0f}%)"
        tw, _ = _text_size(draw, r_lbl, f_label)
        draw.text((cx - tw // 2, gy1 + 30 * s), r_lbl, fill=MUTED, font=f_label)

    out = img.resize((w // s, h // s), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path)


def render_zeroshot_knn_chart(
    bench: dict[str, Any],
    out_path: Path,
) -> None:
    """Render Zero-Shot Classification & Vision k-NN Probe summary chart."""
    s = 2
    w, h = 960 * s, 444 * s
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)

    f_title = _load_font(20 * s, bold=True)
    f_sub = _load_font(12 * s, bold=False)
    f_label = _load_font(12 * s, bold=False)
    f_bold = _load_font(12 * s, bold=True)

    zs = bench.get("zero_shot", {})
    knn = bench.get("knn_probe", {})

    stl1 = 100.0 * zs["stl10"]["top1"]
    stl5 = 100.0 * zs["stl10"]["top5"]
    draw.text((32 * s, 20 * s), "Zero-Shot Classification & Vision Backbone k-NN Probes", fill=TEXT, font=f_title)
    draw.text(
        (32 * s, 48 * s),
        f"0% training overlap — STL-10 hits {stl1:.1f}% Top-1 / {stl5:.1f}% Top-5; k-NN probes show strong fine-grained visual clustering",
        fill=MUTED,
        font=f_sub,
    )

    p = (32 * s, 82 * s, 928 * s, 412 * s)
    _draw_rounded_rect(draw, p, radius=10 * s, fill=PANEL, outline=BORDER, width=s)

    items = [
        ("STL-10 (10 classes)", 100.0 * zs["stl10"]["top1"], 100.0 * zs["stl10"]["top5"], None),
        ("CIFAR-10 (10 classes, 32px)", 100.0 * zs["cifar10"]["top1"], 100.0 * zs["cifar10"]["top5"], None),
        ("CIFAR-100 (100 classes)", 100.0 * zs["cifar100"]["top1"], 100.0 * zs["cifar100"]["top5"], 100.0 * knn["cifar100"]["knn_top1"]),
        ("Oxford-IIIT Pets (37 breeds)", 100.0 * zs["pets"]["top1"], 100.0 * zs["pets"]["top5"], 100.0 * knn["pets"]["knn_top1"]),
    ]

    # Legend
    lx = p[0] + 240 * s
    ly = p[1] + 14 * s
    for lbl, col in [("Zero-Shot Top-1", CYAN), ("Zero-Shot Top-5", VIOLET), ("Vision Cosine k-NN Top-1", EMERALD)]:
        draw.rectangle((lx, ly + 4 * s, lx + 14 * s, ly + 16 * s), fill=col)
        draw.text((lx + 20 * s, ly), lbl, fill=TEXT, font=f_label)
        tw, _ = _text_size(draw, lbl, f_label)
        lx += tw + 46 * s

    bx0 = p[0] + 236 * s
    bx1 = p[2] - 74 * s
    for pct in [0, 20, 40, 60, 80, 100]:
        gx = int(bx0 + (pct / 100.0) * (bx1 - bx0))
        draw.line([(gx, p[1] + 46 * s), (gx, p[3] - 32 * s)], fill=GRID, width=s)
        lbl = f"{pct}%"
        tw, _ = _text_size(draw, lbl, f_label)
        draw.text((gx - tw // 2, p[3] - 24 * s), lbl, fill=MUTED, font=f_label)

    ry = p[1] + 58 * s
    for name, top1, top5, knn1 in items:
        draw.text((p[0] + 18 * s, ry + 14 * s), name, fill=TEXT, font=f_bold)
        bh = 13 * s
        w1 = int((top1 / 100.0) * (bx1 - bx0))
        w5 = int((top5 / 100.0) * (bx1 - bx0))
        _draw_rounded_rect(draw, (bx0, ry, bx0 + max(w1, 4 * s), ry + bh), 3 * s, CYAN)
        draw.text((bx0 + w1 + 8 * s, ry - 2 * s), f"{top1:.1f}%", fill=CYAN, font=f_bold)

        _draw_rounded_rect(draw, (bx0, ry + 17 * s, bx0 + max(w5, 4 * s), ry + 17 * s + bh), 3 * s, VIOLET)
        draw.text((bx0 + w5 + 8 * s, ry + 15 * s), f"{top5:.1f}%", fill=VIOLET, font=f_bold)

        if knn1 is not None:
            wk = int((knn1 / 100.0) * (bx1 - bx0))
            _draw_rounded_rect(draw, (bx0, ry + 34 * s, bx0 + max(wk, 4 * s), ry + 34 * s + bh), 3 * s, EMERALD)
            draw.text((bx0 + wk + 8 * s, ry + 32 * s), f"{knn1:.1f}%", fill=EMERALD, font=f_bold)
        ry += 62 * s

    out = img.resize((w // s, h // s), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path)


# ----------------------------------------------------------------------
# Release Config & Model Card Builder
# ----------------------------------------------------------------------


def build_hf_config(embed_cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "architectures": ["DeepKediEmbedModel"],
        "auto_map": {
            "AutoConfig": "configuration_deepkedi_embed.DeepKediEmbedConfig",
            "AutoModel": "modeling_deepkedi_embed.DeepKediEmbedModel",
        },
        "model_type": "deepkedi_embed",
        "name": embed_cfg.get("name", "deepkedi-embed-base"),
        "preset": embed_cfg.get("preset", "base"),
        "embed_dim": int(embed_cfg["embed_dim"]),
        "mrl_dims": list(embed_cfg["mrl_dims"]),
        "init_logit_scale": float(embed_cfg.get("init_logit_scale", math.log(10.0))),
        "init_logit_bias": float(embed_cfg.get("init_logit_bias", -10.0)),
        "max_logit_scale": float(embed_cfg.get("max_logit_scale", math.log(100.0))),
        "init_std": float(embed_cfg.get("init_std", 0.02)),
        "image_mean": list(embed_cfg.get("image_mean", [0.5, 0.5, 0.5])),
        "image_std": list(embed_cfg.get("image_std", [0.5, 0.5, 0.5])),
        "vision_config": dict(embed_cfg["vision"]),
        "text_config": dict(embed_cfg["text"]),
        "pad_token_id": int(embed_cfg["text"].get("pad_token_id", 0)),
        "torch_dtype": "float32",
    }


def _parse_eval_progression(metrics_path: Path) -> list[dict[str, Any]]:
    if not metrics_path.exists():
        return []
    pts: list[dict[str, Any]] = []
    for line in metrics_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        rec = json.loads(s)
        val = rec.get("val")
        if not isinstance(val, dict):
            continue
        by_d = val.get("by_domain", {})
        pts.append(
            {
                "step": int(rec["step"]),
                "mean_r1": float(val["mean_r1"]),
                "i2t_r1": float(val["i2t_r1"]),
                "t2i_r1": float(val["t2i_r1"]),
                "i2t_r5": float(val["i2t_r5"]),
                "t2i_r5": float(val["t2i_r5"]),
                "cos_gap": float(val.get("cos_gap", 0.0)),
                "i2t_medr": float(val.get("i2t_medr", 0.0)),
                "docci_r1": float(by_d["spatial_comp"]["mean_r1"]) if "spatial_comp" in by_d else None,
                "coco_r1": float(by_d["human_photo"]["mean_r1"]) if "human_photo" in by_d else None,
                "ocr_r1": float(by_d["ocr_doc"]["mean_r1"]) if "ocr_doc" in by_d else None,
            }
        )
    # Deduplicate by step keeping latest entry
    dedup: dict[int, dict[str, Any]] = {}
    for p in pts:
        dedup[p["step"]] = p
    return [dedup[k] for k in sorted(dedup.keys())]


def build_model_card(
    repo_id: str,
    embed_cfg: dict[str, Any],
    bench: dict[str, Any],
    summary: dict[str, Any],
    meta: dict[str, Any],
    eval_points: list[dict[str, Any]],
    weights_mb: float,
) -> str:
    ret = bench["retrieval"]
    by_dom = ret["by_domain"]
    mrl = ret["mrl"]
    zs = bench["zero_shot"]
    knn = bench["knn_probe"]

    total_steps = int(summary.get("steps_completed", 24960))
    best_step = int(meta.get("global_step", total_steps))
    best_r1 = 100.0 * float(ret["mean_r1"])

    mrl_rows = []
    full_r1 = 100.0 * float(mrl["768"]["mean_r1"])
    for dim in sorted(int(k) for k in mrl.keys()):
        d = mrl[str(dim)]
        mr1 = 100.0 * float(d["mean_r1"])
        pct = 100.0 * mr1 / max(full_r1, 1e-6)
        mrl_rows.append(
            f"| **`{dim}`** | `{100.0*d['i2t_r1']:.1f}%` | `{100.0*d['t2i_r1']:.1f}%` | "
            f"**`{mr1:.1f}%`** | `{d['cos_gap']:.3f}` | **`{pct:.1f}%`** |"
        )

    # Pick milestone steps for progression table (always include best_step)
    train_epochs = int(meta.get("train_config", {}).get("epochs", 4))
    if total_steps <= 5000:
        raw_targets = [150, 450, 900, 1350, 1800, 2250, 2700, best_step, total_steps]
    elif total_steps <= 21000:
        raw_targets = [500, 1000, 2500, 5000, 8000, 12000, 16000, best_step, total_steps]
    else:
        raw_targets = [250, 2000, 6000, 10000, 15000, 18000, 22000, best_step, total_steps]
    target_steps = sorted(set(raw_targets))
    prog_rows = []
    used: set[int] = set()
    for ts in target_steps:
        if not eval_points:
            break
        closest = min(eval_points, key=lambda p: abs(p["step"] - ts))
        if closest["step"] in used:
            continue
        used.add(closest["step"])
        ep = float(train_epochs) * closest["step"] / max(total_steps, 1)
        tag = " ★ best" if closest["step"] == best_step else ""
        prog_rows.append(
            f"| `{closest['step']:,}` ({ep:.1f} ep{tag}) | **`{100*closest['mean_r1']:.1f}%`** | "
            f"`{100*closest['i2t_r5']:.1f}%` | `{100*(closest['docci_r1'] or 0):.1f}%` | "
            f"`{100*(closest['coco_r1'] or 0):.1f}%` | `{100*(closest['ocr_r1'] or 0):.1f}%` | "
            f"`{closest['cos_gap']:.3f}` | `{closest['i2t_medr']:.0f}` |"
        )

    v = embed_cfg["vision"]
    t = embed_cfg["text"]
    img_sz = int(v.get("image_size", 256))
    is_512 = img_sz >= 512
    model_title = "DeepKedi-Embed-Base-161M-512" if is_512 else "DeepKedi-Embed-Base-161M"
    patch_grid = img_sz // int(v["patch_size"])
    num_patches = patch_grid * patch_grid
    vlm_ps = 4 if is_512 else 2
    vlm_d = int(v["d_model"]) * vlm_ps * vlm_ps
    vlm_grid = patch_grid // vlm_ps
    vlm_toks = vlm_grid * vlm_grid
    stage_cost = "~\\$16.60" if is_512 else "~\\$14.50"
    stage_desc = (
        f"Stage 1 `400K` (`256×256`) → Stage A `950K` (`256×256`) → Stage B `100K` (`512×512` high-res adaptation with `siglip2-so400m-patch16-512` + Procrustes SVD — `{stage_cost}` total single-GPU RunPod compute)"
        if is_512
        else f"`400K` Stage 1 + `950K` Stage A open-vocab continuation with Procrustes SVD teacher alignment — `{stage_cost}` total single-GPU RunPod compute"
    )
    sibling_note = (
        "\n> **Fast `256×256` Sibling:** For ultra-fast thumbnail / general-purpose embedding (`4×` faster vision encoding, `76.3%` STL-10 zero-shot), see **[`edededdy/DeepKedi-Embed-Base-161M`](https://huggingface.co/edededdy/DeepKedi-Embed-Base-161M)**. Use this **`512×512`** release for high-resolution photography, spatial/compositional search, scene-text/document OCR, and AnyRes `512×512` VLM tiling.\n"
        if is_512
        else "\n> **High-Resolution `512×512` Sibling:** For `4×`-pixel high-res retrieval, OCR/documents, and AnyRes VLM tiling, see **[`edededdy/DeepKedi-Embed-Base-161M-512`](https://huggingface.co/edededdy/DeepKedi-Embed-Base-161M-512)**.\n"
    )

    return f"""---
license: apache-2.0
language:
- en
pipeline_tag: zero-shot-image-classification
library_name: transformers
datasets:
- lmms-lab/LLaVA-ReCap-558K
- pixparse/cc3m-wds
- lmms-lab/COCO-Caption
- lmms-lab/flickr30k
- HuggingFaceM4/the_cauldron
- AKCIT/docci
tags:
- deepkedi
- siglip
- matryoshka
- mrl
- image-text-embedding
- vision-encoder
- 2d-rope
- dual-encoder
- distillation
- from-scratch
---

<p align="center"><img src="deep_kedi.jpg" alt="DeepKedi logo" width="640"></p>

# {model_title}

`{model_title}` is a compact, from-scratch **161.07M-parameter Image/Text Dual-Encoder** (`93.22M` axial 2D-RoPE Vision Transformer + `67.86M` Bidirectional Text Encoder) trained with **SigLIP pairwise sigmoid loss**, **Matryoshka Representation Learning (MRL `128 / 256 / 512 / 768`)**, and offline SigLIP-2-SO400M distillation across **~1.25M+ unique open images** ({stage_desc}).
{sibling_note}
It serves two roles out of the box:
1. **Standalone Image/Text Embedding & Retrieval Model** — compact `768`-dim embeddings where **`128`-dim MRL (`6×` smaller vectors) scores `{100*mrl['128']['mean_r1']:.1f}%` Mean R@1** (`{100*mrl['128']['mean_r1']/mrl['768']['mean_r1']:.1f}%` of `768`-dim!) and **native Hugging Face `transformers` (`trust_remote_code=True`) support** verified to **`< 1e-6` max absolute embedding difference** against native `deepkedi`.
2. **VLM-Ready Vision Backbone for `DeepKedi-404M-A149M-VL`** — `d_vision = 768` matches `DeepKedi-376M-A149M` 1:1, uses dynamic **axial 2D-RoPE** (`{patch_grid}×{patch_grid} = {num_patches:,}` patches at `{img_sz}×{img_sz}`), and exposes `get_vlm_features(pixel_values, layer_idx=-2, pixel_shuffle={vlm_ps})` (`{vlm_toks}` visual tokens per `{img_sz}×{img_sz}` tile — ready for `1,024×1,024` AnyRes tiling!).

### Headline Results (`checkpoint_best`, step `{best_step:,}`, `{img_sz}×{img_sz}`)

- **`{best_r1:.1f}%` Held-Out Mean R@1** (`{100*ret['i2t_r1']:.1f}%` I2T / `{100*ret['t2i_r1']:.1f}%` T2I; **`{100*ret['i2t_r5']:.1f}%` I2T R@5** / `{100*ret['t2i_r5']:.1f}%` T2I R@5; **Median Rank `5 / 6` out of `1,500`** vs random `0.07%` R@1 / `750` MedR)
- **`{50*(by_dom['spatial_comp']['i2t_r1']+by_dom['spatial_comp']['t2i_r1']):.1f}%` Mean R@1 / `{100*by_dom['spatial_comp']['i2t_r5']:.1f}%` I2T R@5** on **DOCCI Spatial/Compositional** (`500` held-out pairs — `200×` random)
- **`{50*(by_dom['human_photo']['i2t_r1']+by_dom['human_photo']['t2i_r1']):.1f}%` Mean R@1 / `{100*by_dom['human_photo']['i2t_r5']:.1f}%` I2T R@5** on **COCO-2017 Human Photo** (`500` held-out pairs — `149×` random)
- **`{50*(by_dom['ocr_doc']['i2t_r1']+by_dom['ocr_doc']['t2i_r1']):.1f}%` Mean R@1 / `{100*by_dom['ocr_doc']['i2t_r5']:.1f}%` I2T R@5** on **TextCaps Scene-Text OCR** (`500` held-out pairs at `256×256` — `50×` random)
- **`{100*mrl['128']['mean_r1']:.1f}%` Mean R@1 at `128`-dim MRL** — **`{100*mrl['128']['mean_r1']/mrl['768']['mean_r1']:.1f}%` retention** with `6×` smaller index vectors
- **`{100*zs['stl10']['top1']:.1f}%` Top-1 / `{100*zs['stl10']['top5']:.1f}%` Top-5** Zero-Shot on **STL-10** (`0%` training overlap)

*Part of the DeepKedi open research series ([github.com/EdmundMartin/DeepKedi](https://github.com/EdmundMartin/DeepKedi)).*

---

## Quick Start (`transformers`)

Loads directly with Hugging Face `transformers` (`trust_remote_code=True`) — **no `deepkedi` package required**:

```python
import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer

repo_id = "{repo_id}"
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(repo_id)
model = AutoModel.from_pretrained(repo_id, trust_remote_code=True).to(device).eval()

# 1. Encode images (built-in pure-PyTorch center-crop + bilinear antialias + normalize)
images = [Image.open("cat.jpg"), Image.open("street_sign.jpg")]
pixel_values = model.preprocess_images(images).to(device)

# 2. Encode texts (note: trained with add_special_tokens=False)
captions = ["a fluffy cat sitting on a wooden desk", "a red stop sign on a city street"]
text_inputs = tokenizer(
    captions,
    padding=True,
    truncation=True,
    max_length=128,
    add_special_tokens=False,
    return_tensors="pt",
).to(device)

with torch.no_grad():
    out = model(
        pixel_values=pixel_values,
        input_ids=text_inputs["input_ids"],
        attention_mask=text_inputs["attention_mask"],
    )
    # Cosine similarity matrix [N_images, N_texts]
    cos_sim = out.image_embeds @ out.text_embeds.T
    # Calibrated SigLIP pairwise match probabilities
    probs = torch.sigmoid(out.logits_per_image)

print("Cosine similarity:\\n", cos_sim)
print("SigLIP match probabilities:\\n", probs)
```

### Matryoshka (`128`-dim) Fast Vector Search (`98%` Quality Retention, `6×` Smaller Index)

```python
with torch.no_grad():
    img_128 = model.get_image_features(pixel_values, truncate_dim=128)
    txt_128 = model.get_text_features(
        text_inputs["input_ids"],
        attention_mask=text_inputs["attention_mask"],
        truncate_dim=128,
    )
    scores_128 = img_128 @ txt_128.T
```

### Phase-2 VLM Spatial Patch Extraction (`{vlm_toks}` Visual Tokens per `{img_sz}×{img_sz}` Tile)

```python
with torch.no_grad():
    # Penultimate ViT layer (-2) + {vlm_ps}x{vlm_ps} PixelShuffle: [B, {vlm_toks}, {vlm_d}], grid=({vlm_grid}, {vlm_grid})
    vlm_tokens, grid = model.get_vlm_features(pixel_values, layer_idx=-2, pixel_shuffle={vlm_ps})
    print(vlm_tokens.shape, grid)
```

### Native `deepkedi` Helper

```python
from deepkedi.eval import DeepKediEmbedder

embedder = DeepKediEmbedder.from_pretrained("release/DeepKedi-Embed-Base-161M", device="cuda")
scores = embedder.similarity(["cat.jpg", "dog.jpg"], ["a photo of a cat", "a photo of a dog"], dim=128)
```

### 3-Stage Scaling Progression (`256px 400K` → `256px 1.25M+` → **`512×512` High-Res**)

| Metric | Stage 1 (`256px`, 400K) | Stage A (`256px`, 1.25M+) | **This Release (`{img_sz}×{img_sz}`)** | Gain vs Stage 1 |
|---|---:|---:|---:|---:|
| **Overall Mean R@1 (`768d` / `128d`)** | `24.6%` / `24.1%` | `27.0%` / `27.6%` | **`{100*ret['mean_r1']:.1f}%` / `{100*mrl['128']['mean_r1']:.1f}%`** | **`+{100*ret['mean_r1']-24.6:.1f}` / `+{100*mrl['128']['mean_r1']-24.1:.1f}` pts** |
| **Overall I2T / T2I R@5** | `50.7%` / `49.3%` | `54.5%` / `50.3%` | **`{100*ret['i2t_r5']:.1f}%` / `{100*ret['t2i_r5']:.1f}%`** | **`+{100*ret['i2t_r5']-50.7:.1f}` / `+{100*ret['t2i_r5']-49.3:.1f}` pts** |
| **Overall Median Rank (`I2T / T2I`, of 1,500)** | `5 / 6` | `4 / 5` | **`{ret['i2t_medr']:.0f} / {ret['t2i_medr']:.0f}`** | **Top 0.2% of 1,500** |
| **DOCCI Spatial Mean R@1 / I2T R@5** | `39.9%` / `75.2%` | `45.8%` / `80.2%` | **`{100*by_dom['spatial_comp']['mean_r1']:.1f}%` / `{100*by_dom['spatial_comp']['i2t_r5']:.1f}%`** | **`+{100*by_dom['spatial_comp']['mean_r1']-39.9:.1f}` / `+{100*by_dom['spatial_comp']['i2t_r5']-75.2:.1f}` pts** |
| **COCO Human Photo Mean R@1 / I2T R@5** | `29.7%` / `60.8%` | `28.1%` / `56.4%` | **`{100*by_dom['human_photo']['mean_r1']:.1f}%` / `{100*by_dom['human_photo']['i2t_r5']:.1f}%`** | **`+{100*by_dom['human_photo']['mean_r1']-29.7:.1f}` pts** |
| **TextCaps OCR Mean R@1 / T2I R@5** | `10.0%` / `26.2%` | `13.3%` / `31.0%` | **`{100*by_dom['ocr_doc']['mean_r1']:.1f}%` / `{100*by_dom['ocr_doc']['t2i_r5']:.1f}%`** | **`+{100*by_dom['ocr_doc']['mean_r1']-10.0:.1f}` / `+{100*by_dom['ocr_doc']['t2i_r5']-26.2:.1f}` pts** |
| **STL-10 Zero-Shot Top-1 / Top-5** | `73.7%` / `98.0%` | `76.3%` / `98.1%` | **`{100*zs['stl10']['top1']:.1f}%` / `{100*zs['stl10']['top5']:.1f}%`** | *(96px thumbnails)* |

---

## Benchmark Visualizations

### Held-Out Retrieval Progression (`0 → {total_steps:,}` Steps, `{train_epochs}` Epochs)

<p align="center"><img src="assets/chart_training_progression.png" alt="12-Epoch Training Progression" width="940"></p>

### Domain Retrieval Breakdown & Matryoshka (MRL) Dimension Retention

<p align="center"><img src="assets/chart_domain_and_mrl.png" alt="Domain Retrieval and MRL Retention" width="940"></p>

### Zero-Shot Classification & Vision Backbone k-NN Probes

<p align="center"><img src="assets/chart_zeroshot_and_knn.png" alt="Zero-Shot Classification and k-NN Probes" width="940"></p>

---

## Detailed Evaluation Tables

### 1. Held-Out Multi-Domain Retrieval (`1,500` Pairs, `256×256`)

| Slice | Pairs | Random R@1 | I2T R@1 | I2T R@5 | T2I R@1 | T2I R@5 | Mean R@1 | Cos Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | 1,500 | `0.07%` | **`{100*ret['i2t_r1']:.1f}%`** | **`{100*ret['i2t_r5']:.1f}%`** | **`{100*ret['t2i_r1']:.1f}%`** | **`{100*ret['t2i_r5']:.1f}%`** | **`{100*ret['mean_r1']:.1f}%`** | `{ret['cos_gap']:.3f}` |
| **`spatial_comp` (DOCCI)** | 500 | `0.20%` | **`{100*by_dom['spatial_comp']['i2t_r1']:.1f}%`** | **`{100*by_dom['spatial_comp']['i2t_r5']:.1f}%`** | **`{100*by_dom['spatial_comp']['t2i_r1']:.1f}%`** | **`{100*by_dom['spatial_comp']['t2i_r5']:.1f}%`** | **`{100*by_dom['spatial_comp']['mean_r1']:.1f}%`** | `{by_dom['spatial_comp']['cos_gap']:.3f}` |
| **`human_photo` (COCO-2017)** | 500 | `0.20%` | **`{100*by_dom['human_photo']['i2t_r1']:.1f}%`** | **`{100*by_dom['human_photo']['i2t_r5']:.1f}%`** | **`{100*by_dom['human_photo']['t2i_r1']:.1f}%`** | **`{100*by_dom['human_photo']['t2i_r5']:.1f}%`** | **`{100*by_dom['human_photo']['mean_r1']:.1f}%`** | `{by_dom['human_photo']['cos_gap']:.3f}` |
| **`ocr_doc` (TextCaps)** | 500 | `0.20%` | **`{100*by_dom['ocr_doc']['i2t_r1']:.1f}%`** | **`{100*by_dom['ocr_doc']['i2t_r5']:.1f}%`** | **`{100*by_dom['ocr_doc']['t2i_r1']:.1f}%`** | **`{100*by_dom['ocr_doc']['t2i_r5']:.1f}%`** | **`{100*by_dom['ocr_doc']['mean_r1']:.1f}%`** | `{by_dom['ocr_doc']['cos_gap']:.3f}` |

*Overall `R@10`: **`{100*ret['i2t_r10']:.1f}%`** I2T / **`{100*ret['t2i_r10']:.1f}%`** T2I; Median Rank: **`{ret['i2t_medr']:.0f}`** (I2T) / **`{ret['t2i_medr']:.0f}`** (T2I) out of `1,500` candidates (random `750`).*

### 2. Matryoshka Representation Learning (MRL) Truncation Sweep

| Truncated Dim | I2T R@1 | T2I R@1 | Mean R@1 | Cos Gap | Retention vs `768` |
|---:|---:|---:|---:|---:|---:|
{chr(10).join(mrl_rows)}

### 3. Zero-Shot Classification & Vision Cosine k-NN Probes (`0%` Training Overlap)

| Benchmark | Classes | Samples | Zero-Shot Top-1 | Zero-Shot Top-5 | Vision Cosine k-NN Top-1 | Notes |
|---|---:|---:|---:|---:|---:|---|
| **STL-10** | 10 | 2,000 | **`{100*zs['stl10']['top1']:.1f}%`** | **`{100*zs['stl10']['top5']:.1f}%`** | — | Clean 96×96 natural objects |
| **CIFAR-10** | 10 | 2,000 | `{100*zs['cifar10']['top1']:.1f}%` | `{100*zs['cifar10']['top5']:.1f}%` | — | 32×32 thumbnails upscaled 8× |
| **CIFAR-100** | 100 | 2,000 | `{100*zs['cifar100']['top1']:.1f}%` | `{100*zs['cifar100']['top5']:.1f}%` | **`{100*knn['cifar100']['knn_top1']:.1f}%`** | 32×32 thumbnails, fine labels |
| **Oxford-IIIT Pets** | 37 | 2,000 | `{100*zs['pets']['top1']:.1f}%` | `{100*zs['pets']['top5']:.1f}%` | **`{100*knn['pets']['knn_top1']:.1f}%`** | Rare breed taxonomy strings rarely in 400K captions |
| **Food-101** | 101 | 2,000 | `{100*zs['food101']['top1']:.1f}%` | `{100*zs['food101']['top5']:.1f}%` | — | Fine-grained dish names |
| **Flowers-102** | 102 | 1,020 | `{100*zs['flowers102']['top1']:.1f}%` | `{100*zs['flowers102']['top5']:.1f}%` | — | Rare botanical Latin/species names |

### 4. Training Progression (`0 → {total_steps:,}` Steps, 12 Epochs)

| Step (Epoch) | Overall Mean R@1 | Overall I2T R@5 | DOCCI R@1 | COCO R@1 | TextCaps R@1 | Cos Gap | I2T MedR |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(prog_rows)}

---

## Architecture

| Component | Specification |
|---|---|
| **Total Parameters** | **161.07M** (`93.22M` Vision Encoder + `67.86M` Text Encoder; `~307 MB` in `bf16` / `{weights_mb:.0f} MB` in `fp32`) |
| **Vision Encoder (`DeepKediVisionEncoder`)** | `{v['n_layers']}` layers, `d_model = {v['d_model']}` (1:1 match to `DeepKedi-376M-A149M`), `{v['n_heads']}` heads (`head_dim = {v['head_dim']}`), SwiGLU (`intermediate_size = {v['intermediate_size']}`), QK-Norm, Pre-RMSNorm, **Dynamic Axial 2D-RoPE** (`theta = {v['rope_theta']:.0f}`), patch size `{v['patch_size']}` (`16×16 = 256` patches at `{v['image_size']}×{v['image_size']}`), SigLIP-style **Multihead Attention Pooling (MAP)** |
| **Text Encoder (`DeepKediTextEncoder`)** | `{t['n_layers']}` layers, `d_model = {t['d_model']}`, `{t['n_heads']}` heads (`head_dim = {t['head_dim']}`), SwiGLU (`intermediate_size = {t['intermediate_size']}`), QK-Norm, 1D-RoPE (`max_seq_len = {t['max_seq_len']}`), factorized token embeddings (`{t['vocab_size']:,} × {t['token_embed_dim']} → {t['d_model']}`), masked MAP pooling |
| **Shared Embedding Space** | `embed_dim = {embed_cfg['embed_dim']}`, Matryoshka nested prefixes `{embed_cfg['mrl_dims']}`, L2-normalized with learned SigLIP `logit_scale` & `logit_bias` |
| **Tokenizer** | DeepKedi 32,768-token 4-domain Byte-level BPE (shared with `DeepKedi-376M-A149M`; SVD warm-started from `DeepKedi-404M-A149M` Stage 1 token embeddings) |
| **VLM Compatibility** | `get_vlm_features(pixel_values, layer_idx=-2, pixel_shuffle=2)` yields `[B, 64, 3072]` spatial tokens (`8×8` grid) per `256×256` image; dynamic 2D-RoPE accepts arbitrary patch-aligned resolutions (`384×384`, `512×512`, rectangular) with zero weight interpolation |

---

## Training Recipe (`1.25M+` Unique Images — `~\\$14.50` Total Cloud Compute)

### Stage 1 — 4-Pillar Base (`400K` Pairs, 12 Epochs, `24,960` Steps, `~\\$8.30`)
- **Mix**: `45%` Dense Web (`LLaVA-ReCap-558K` 130K, `CC3M-WDS` 50K), `25%` Human Photo (`COCO` 40K, `Flickr30k` 30K, `localized_narratives` 30K), `15%` Spatial (`DOCCI` 9.6K × 2, `localized_narratives` 40.8K), `15%` OCR/Docs (`TextCaps` 21K, `ChartQA` 15K, `OCR-VQA` 12K, `DocVQA` 9K, `AI2D` 2.4K).
- **Result**: `24.6%` Mean R@1 (`39.9%` DOCCI, `29.7%` COCO, `10.0%` TextCaps, `73.7%` STL-10).

### Stage A — Open-Vocab Scale-Up Continuation (`950K` Pairs / `861K` Brand-New, 4 Epochs, `19,988` Steps, `~\\$6.20`)
- **Mix (`embed_scale_1m`, zero-unpack binary `.bin` packs)**: `73.0%` fresh Dense Web (`CC3M-WDS` `skip 50K` 380K, `LLaVA-ReCap-558K` `skip 130K` 320K), `12.4%` Spatial (`localized_narratives` `skip 70.8K` 100K + `DOCCI` 9.6K × 2 replay), `9.9%` OCR/Charts (fresh `TextVQA` 20K, `ST-VQA` 16K, `PlotQA` 15K, `DVQA` 10K + replay `TextCaps` 15K, `ChartQA` 10.4K, `DocVQA` 9K), `4.7%` Photo Replay (`COCO` 25K, `Flickr30k` 20K).
- **Warm-Start Alignment**: Loaded `Stage 1 checkpoint_best` via `--init-from`, preserved converged `logit_scale` / `logit_bias`, and aligned the shared `768 → 1152` `teacher_proj` on step 0 via **closed-form Orthogonal Procrustes SVD** (`W = U @ Vt` from `svd(T.T @ S)`), eliminating representation scrambling.
- **Optimization**: `AdamW` (`lr = 2.5e-4`, `wd = 0.05`, `500`-step warmup + cosine decay to `5%`), `bs = 192`, `bf16` autocast, `1× NVIDIA A40` Secure Cloud (`8.96h`, `~\\$5.54` training + `~\\$0.44` teacher cache completion).

### Stage B — High-Resolution `512×512` Adaptation (`100K` High-Res `1024px` Pairs, 3 Epochs, `3,393` Steps, `~\\$2.07`)
- **Mix (`embed_highres_100k`, zero-unpack `.bin` packs at `max_side=1024`)**: `45.5%` OCR/Docs/Charts (`DocVQA` 9K, `ChartQA` 15K, `TextCaps` 15K, `OCR-VQA` 8K, `AI2D` 2.4K), `31.5%` High-Res Spatial (`DOCCI` 9.6K × 2, `localized_narratives` 15K), `23.0%` Photo/Dense (`COCO` 12K, `Flickr30k` 8K, `LLaVA-ReCap` 5K).
- **Adaptation**: Loaded `Stage A checkpoint_best` via `--init-from`, switched axial 2D-RoPE cleanly to **`512×512`** (`32×32 = 1,024` patches/image), Procrustes SVD aligned `teacher_proj` to **`google/siglip2-so400m-patch16-512`** (`cos +0.037 → +0.754` on step 0!), trained 3 epochs (`bs=96`, `--grad-checkpointing`, `lr=1e-4`, `warmup=100`, `1× NVIDIA RTX PRO 4500 Blackwell`, `2.41h`).

### Held-Out Validation Suite (`1,500` Pairs, 0% Overlap)
- `COCO-Caption2017` val (`500`), `AKCIT/docci` test (`500`), `the_cauldron/textcaps` held-out slice (`500`, `skip=21K`).

---

## Limitations & Roadmap

- **Resolution ceiling (`256×256`)**: Strong on scene semantics, spatial layout, and prominent signage, but physically pixel-limited on tiny dense document text (`TextCaps R@1 = 10.0%`). Planned **Phase 1.5** (`512×512` high-res adaptation using the existing axial 2D-RoPE backbone) directly addresses dense OCR and documents.
- **Fine-grained zero-shot taxonomy**: Trained on 400K general captions rather than web-scale billions of image-alt-text pairs, so rare fine-grained species/breed/dish names score much higher under visual k-NN probing (`Pets: 21.1%` k-NN vs `2.6%` zero-shot) than zero-shot string matching.
- **English-centric**: Captions and BPE tokenizer are primarily English.
- **Next**: Phase 1.5 (`512×512` adaptation) & Phase 2 (`DeepKedi-404M-A149M-VL` multimodal LLM with AnyRes tiling).

---

## Files

| File | Contents |
|---|---|
| `model.safetensors` | Master `fp32` weights (`{weights_mb:.1f} MB`, zero conversion between native `deepkedi` and `transformers`) |
| `config.json` | Hugging Face `DeepKediEmbedConfig` (`auto_map` for `AutoConfig` & `AutoModel`) |
| `configuration_deepkedi_embed.py` / `modeling_deepkedi_embed.py` | Self-contained `transformers` implementation (`trust_remote_code=True`) |
| `embed_config.json` / `meta.json` | Native `deepkedi` `DualEncoderConfig` and checkpoint metadata |
| `tokenizer.json` / `tokenizer_config.json` | DeepKedi 32K Byte-level BPE tokenizer |
| `BENCHMARKS.md` / `benchmark_results.json` | Raw evaluation report and machine-readable benchmark metrics |
| `deep_kedi.jpg` / `assets/*.png` | Mascot banner and benchmark charts |

## Acknowledgements

- Pairwise sigmoid loss follows **SigLIP** (Zhai et al., 2023); offline teacher distillation uses **`google/siglip2-so400m-patch16-256`** (Tschannen et al., 2025, Apache 2.0).
- Nested embeddings follow **Matryoshka Representation Learning** (Kusupati et al., 2022).
- Datasets: `LLaVA-ReCap-558K`, `CC3M-WDS`, `COCO-Caption`, `Flickr30k`, `DOCCI`, and `HuggingFaceM4/the_cauldron` (`localized_narratives`, `textcaps`, `chartqa`, `ocrvqa`, `docvqa`, `ai2d`).

*Updated 2027-01-02 from `deepkedi_embed_base_512_highres/checkpoint_best` (`512×512` Stage B high-res adaptation on top of Stage 1 `400K` + Stage A `950K`).*
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Package a DeepKedi Dual-Encoder standalone release.")
    parser.add_argument(
        "--run-dir",
        type=str,
        required=True,
        help="Path to downloaded/local run dir containing checkpoint_best/, tokenizer/, benchmark_results.json, etc.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="release/DeepKedi-Embed-Base-161M",
        help="Destination release directory.",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default="edededdy/DeepKedi-Embed-Base-161M",
        help="Target Hugging Face Hub repo ID referenced in README Quick Start.",
    )
    parser.add_argument(
        "--banner",
        type=str,
        default="release/DeepKedi-376M-A149M-Base/deep_kedi.jpg",
        help="Optional mascot banner image to copy into the release root.",
    )
    parser.add_argument(
        "--fallback-tokenizer-config",
        type=str,
        default="release/DeepKedi-376M-A149M-Base/tokenizer_config.json",
        help="Fallback tokenizer_config.json if run tokenizer/ only has tokenizer.json.",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    ckpt_dir = run_dir / "checkpoint_best"
    tok_dir = run_dir / "tokenizer"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "assets").mkdir(parents=True, exist_ok=True)

    # 1. Copy master weights + native config + metadata
    weights_src = ckpt_dir / "model.safetensors"
    if not weights_src.exists():
        raise FileNotFoundError(f"Missing weights: {weights_src}")
    weights_dst = out_dir / "model.safetensors"
    shutil.copy2(weights_src, weights_dst)
    weights_mb = weights_src.stat().st_size / (1024 * 1024)

    embed_cfg = json.loads((ckpt_dir / "embed_config.json").read_text(encoding="utf-8"))
    shutil.copy2(ckpt_dir / "embed_config.json", out_dir / "embed_config.json")

    meta_src = ckpt_dir / "meta.json"
    meta = json.loads(meta_src.read_text(encoding="utf-8")) if meta_src.exists() else {}
    if meta_src.exists():
        shutil.copy2(meta_src, out_dir / "meta.json")

    # 2. Write HF config.json + copy self-contained HF transformers modules
    hf_cfg = build_hf_config(embed_cfg)
    (out_dir / "config.json").write_text(json.dumps(hf_cfg, indent=2) + "\n", encoding="utf-8")

    hf_pkg_dir = Path(__file__).resolve().parents[1] / "hf_embed"
    for fname in ("configuration_deepkedi_embed.py", "modeling_deepkedi_embed.py"):
        shutil.copy2(hf_pkg_dir / fname, out_dir / fname)

    # 3. Copy tokenizer files
    tok_json = tok_dir / "tokenizer.json"
    if not tok_json.exists():
        raise FileNotFoundError(f"Missing tokenizer.json: {tok_json}")
    shutil.copy2(tok_json, out_dir / "tokenizer.json")

    tok_cfg_src = tok_dir / "tokenizer_config.json"
    if tok_cfg_src.exists():
        shutil.copy2(tok_cfg_src, out_dir / "tokenizer_config.json")
    else:
        fb = Path(args.fallback_tokenizer_config)
        if fb.exists():
            shutil.copy2(fb, out_dir / "tokenizer_config.json")
        else:
            default_tc = {
                "backend": "tokenizers",
                "bos_token": "<|bos|>",
                "eos_token": "<|eos|>",
                "pad_token": "<|pad|>",
                "model_max_length": 128,
                "tokenizer_class": "PreTrainedTokenizerFast",
            }
            (out_dir / "tokenizer_config.json").write_text(
                json.dumps(default_tc, indent=2) + "\n", encoding="utf-8"
            )

    # 4. Copy banner + benchmark reports
    banner_src = Path(args.banner)
    if banner_src.exists():
        shutil.copy2(banner_src, out_dir / "deep_kedi.jpg")

    for fname in ("BENCHMARKS.md", "benchmark_results.json"):
        src = run_dir / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)

    bench = json.loads((run_dir / "benchmark_results.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    eval_points = _parse_eval_progression(run_dir / "metrics_embed.jsonl")

    # 5. Render crisp 2x supersampled PNG charts
    if eval_points:
        n_ep = int(meta.get("train_config", {}).get("epochs", 4))
        max_st = int(summary.get("steps_completed", eval_points[-1]["step"]))
        img_sz = int(embed_cfg["vision"].get("image_size", 256))
        if img_sz >= 512:
            sub = f"Stage B 512×512 high-res adaptation ({n_ep} epochs, {max_st:,} steps, 100K 1024px mix, SigLIP-2-SO400M-512)"
        elif max_st <= 21000:
            sub = f"Stage A scale_1m continuation ({n_ep} epochs, {max_st:,} steps, 950K pairs, Procrustes SVD + SigLIP-2-SO400M)"
        else:
            sub = f"Held-out validation Mean R@1 (%) across {max_st:,} steps (400K 4-pillar mix, SigLIP-2-SO400M, 256×256)"
        render_training_progression_chart(
            eval_points,
            out_dir / "assets" / "chart_training_progression.png",
            subtitle=sub,
            x_label=f"Optimizer Steps ({n_ep} Epochs)",
        )
    render_domain_and_mrl_chart(bench, out_dir / "assets" / "chart_domain_and_mrl.png")
    render_zeroshot_knn_chart(bench, out_dir / "assets" / "chart_zeroshot_and_knn.png")

    # 6. Write complete HF Model Card
    readme = build_model_card(
        repo_id=args.repo_id,
        embed_cfg=embed_cfg,
        bench=bench,
        summary=summary,
        meta=meta,
        eval_points=eval_points,
        weights_mb=weights_mb,
    )
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    print(f"[Release] Packaged standalone release at: {out_dir}")
    for f in sorted(out_dir.rglob("*")):
        if f.is_file():
            print(f"  {f.relative_to(out_dir)} ({f.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
