"""Parity tests for self-contained HF transformers DeepKediEmbedModel vs native DeepKediDualEncoder."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import torch
from transformers import AutoModel

from deepkedi.models.embeddings import (
    DeepKediDualEncoder,
    build_embed_config,
    save_embed_checkpoint,
)
from deepkedi.scripts.export_embed_release import build_hf_config


def test_hf_embed_model_bit_exact_parity(tmp_path: Path) -> None:
    torch.manual_seed(42)
    cfg = build_embed_config(preset="tiny", vocab_size=512, image_size=128, max_text_len=32)
    native = DeepKediDualEncoder(cfg).eval()

    save_embed_checkpoint(native, tmp_path)
    hf_cfg = build_hf_config(cfg.to_dict())
    (tmp_path / "config.json").write_text(json.dumps(hf_cfg, indent=2), encoding="utf-8")

    hf_pkg = Path(__file__).resolve().parents[1] / "deepkedi" / "hf_embed"
    for fname in ("configuration_deepkedi_embed.py", "modeling_deepkedi_embed.py"):
        shutil.copy2(hf_pkg / fname, tmp_path / fname)

    hf_model = AutoModel.from_pretrained(str(tmp_path), trust_remote_code=True).eval()

    # 1. Exact standard resolution + MRL truncation + logits parity
    pv = torch.randn(3, 3, 128, 128)
    ids = torch.randint(1, 512, (3, 16))
    ids[1, 10:] = 0
    mask = (ids != 0).long()

    with torch.no_grad():
        nat_out = native(pv, ids, attention_mask=mask, compute_loss=False)
        hf_out = hf_model(pixel_values=pv, input_ids=ids, attention_mask=mask)

        assert (nat_out.image_embeds - hf_out.image_embeds).abs().max().item() < 1e-6
        assert (nat_out.text_embeds - hf_out.text_embeds).abs().max().item() < 1e-6
        assert (nat_out.logits_per_image - hf_out.logits_per_image).abs().max().item() < 1e-5
        assert (nat_out.patch_tokens - hf_out.patch_tokens).abs().max().item() < 1e-6

        # 2. Matryoshka truncated embedding parity
        nat_img_64 = native.encode_image(pv, dim=64, normalize=True)
        hf_img_64 = hf_model.get_image_features(pv, truncate_dim=64, normalize=True)
        assert (nat_img_64 - hf_img_64).abs().max().item() < 1e-6

        nat_txt_64 = native.encode_text(ids, attention_mask=mask, dim=64, normalize=True)
        hf_txt_64 = hf_model.get_text_features(ids, attention_mask=mask, truncate_dim=64, normalize=True)
        assert (nat_txt_64 - hf_txt_64).abs().max().item() < 1e-6

        # 3. Variable 2D-RoPE resolution & VLM feature extraction parity
        pv_rect = torch.randn(2, 3, 160, 192)
        nat_vlm, nat_grid = native.vision.get_vlm_features(pv_rect, layer_idx=-2, pixel_shuffle=2)
        hf_vlm, hf_grid = hf_model.get_vlm_features(pv_rect, layer_idx=-2, pixel_shuffle=2)
        assert nat_grid == hf_grid == (5, 6)
        assert (nat_vlm - hf_vlm).abs().max().item() < 1e-6
