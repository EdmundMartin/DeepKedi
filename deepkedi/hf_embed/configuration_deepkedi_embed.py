"""Hugging Face Transformers configuration for DeepKedi Image/Text Dual-Encoder models."""

from __future__ import annotations

import math
from typing import Any

from transformers import PretrainedConfig


DEFAULT_VISION_CONFIG: dict[str, Any] = {
    "image_size": 256,
    "patch_size": 16,
    "in_channels": 3,
    "d_model": 768,
    "n_layers": 12,
    "n_heads": 12,
    "head_dim": 64,
    "intermediate_size": 2048,
    "qk_norm": True,
    "rope_theta": 10000.0,
    "rms_norm_eps": 1e-6,
    "dropout": 0.0,
    "pooling": "map",
    "vlm_feature_layer": -2,
    "vlm_pixel_shuffle": 2,
}

DEFAULT_TEXT_CONFIG: dict[str, Any] = {
    "vocab_size": 32768,
    "d_model": 640,
    "token_embed_dim": 384,
    "n_layers": 10,
    "n_heads": 10,
    "head_dim": 64,
    "intermediate_size": 1728,
    "max_seq_len": 128,
    "qk_norm": True,
    "rope_theta": 10000.0,
    "rms_norm_eps": 1e-6,
    "dropout": 0.0,
    "pooling": "map",
    "pad_token_id": 0,
}


class DeepKediEmbedConfig(PretrainedConfig):
    """Configuration class for :class:`DeepKediEmbedModel` (SigLIP + MRL + 2D-RoPE ViT)."""

    model_type = "deepkedi_embed"

    def __init__(
        self,
        name: str = "deepkedi-embed-base",
        preset: str = "base",
        embed_dim: int = 768,
        mrl_dims: list[int] | None = None,
        init_logit_scale: float = math.log(10.0),
        init_logit_bias: float = -10.0,
        max_logit_scale: float = math.log(100.0),
        init_std: float = 0.02,
        image_mean: list[float] | None = None,
        image_std: list[float] | None = None,
        vision_config: dict[str, Any] | None = None,
        text_config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self.name = name
        self.preset = preset
        self.embed_dim = int(embed_dim)
        self.mrl_dims = list(mrl_dims) if mrl_dims is not None else [128, 256, 512, 768]
        self.init_logit_scale = float(init_logit_scale)
        self.init_logit_bias = float(init_logit_bias)
        self.max_logit_scale = float(max_logit_scale)
        self.init_std = float(init_std)
        self.image_mean = list(image_mean) if image_mean is not None else [0.5, 0.5, 0.5]
        self.image_std = list(image_std) if image_std is not None else [0.5, 0.5, 0.5]

        merged_vision = dict(DEFAULT_VISION_CONFIG)
        if vision_config:
            merged_vision.update(vision_config)
        self.vision_config = merged_vision

        merged_text = dict(DEFAULT_TEXT_CONFIG)
        if text_config:
            merged_text.update(text_config)
        self.text_config = merged_text

        kwargs.setdefault("pad_token_id", int(self.text_config.get("pad_token_id", 0)))
        super().__init__(**kwargs)
