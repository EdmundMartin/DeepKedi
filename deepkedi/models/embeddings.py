"""DeepKedi Image/Text Dual-Encoder Embedding Model (Standalone + VLM-Ready).

Pure-PyTorch, AMD ROCm / CUDA friendly multimodal dual-encoder sharing DeepKedi's
architectural primitives (RMSNorm, SwiGLU, QK-Norm, RoPE, SDPA):

  - ``DeepKediVisionEncoder``: Modern ViT with axial 2D-RoPE (supports variable
    resolutions & aspect ratios), QK-Norm, SwiGLU, and a SigLIP-style Multihead
    Attention Pooling (MAP) head. Always preserves full spatial ``patch_tokens``
    (plus optional intermediate hidden states via ``get_vlm_features``) so the
    exact same vision backbone plugs straight into a Phase-2 DeepKedi-VL LLM.
  - ``DeepKediTextEncoder``: Bidirectional Transformer with 1D-RoPE, QK-Norm,
    SwiGLU, optional factorized token embeddings (keeps small presets compact
    with DeepKedi's 32K BPE tokenizer), and masked MAP/mean pooling.
  - ``DeepKediDualEncoder``: SigLIP pairwise sigmoid contrastive training with
    optional Matryoshka Representation Learning (MRL) multi-dim supervision,
    GradCache-compatible encode methods, and optional teacher distillation.
  - ``DeepKediEmbedder``: Ergonomic inference wrapper for standalone image/text
    encoding, similarity scoring, retrieval, and VLM patch feature extraction.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Literal, Sequence
import yaml

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

from deepkedi.models.layers import RMSNorm, RotaryEmbedding, SwiGLU, apply_rope


PoolingType = Literal["map", "mean"]
EmbedPresetName = Literal["tiny", "nano", "small", "base"]

EMBED_PRESETS: tuple[EmbedPresetName, ...] = ("tiny", "nano", "small", "base")


# ----------------------------------------------------------------------
# Configuration Dataclasses
# ----------------------------------------------------------------------


@dataclass
class VisionEncoderConfig:
    """Configuration for the VLM-ready DeepKedi Vision Transformer."""

    image_size: int = 256
    patch_size: int = 16
    in_channels: int = 3
    d_model: int = 512
    n_layers: int = 12
    n_heads: int = 8
    head_dim: int = 64
    intermediate_size: int = 1408
    qk_norm: bool = True
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    dropout: float = 0.0
    pooling: PoolingType = "map"
    # Preferred layer index for Phase-2 VLM projector extraction (-2 = penultimate)
    vlm_feature_layer: int = -2
    # Default spatial compression factor expected by Phase-2 PixelShuffle projector
    vlm_pixel_shuffle: int = 2

    @property
    def default_grid_size(self) -> tuple[int, int]:
        g = self.image_size // self.patch_size
        return (g, g)

    @property
    def num_patches(self) -> int:
        gh, gw = self.default_grid_size
        return gh * gw

    @property
    def num_vlm_tokens(self) -> int:
        gh, gw = self.default_grid_size
        ps = max(1, self.vlm_pixel_shuffle)
        return (gh // ps) * (gw // ps)


@dataclass
class TextEncoderConfig:
    """Configuration for the bidirectional DeepKedi Text Embedding Encoder."""

    vocab_size: int = 32768
    d_model: int = 512
    # Optional low-rank / factorized embedding width (saves params at 32K vocab)
    token_embed_dim: int | None = 256
    n_layers: int = 8
    n_heads: int = 8
    head_dim: int = 64
    intermediate_size: int = 1408
    max_seq_len: int = 128
    qk_norm: bool = True
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    dropout: float = 0.0
    pooling: PoolingType = "map"
    pad_token_id: int = 0


@dataclass
class DualEncoderConfig:
    """Unified configuration for ``DeepKediDualEncoder`` (SigLIP + MRL + VLM-ready)."""

    name: str = "deepkedi-embed-small"
    preset: str = "small"
    embed_dim: int = 512
    # Optional Matryoshka Representation Learning nested dimensions (must end with embed_dim)
    mrl_dims: list[int] = field(default_factory=lambda: [128, 256, 384, 512])
    # SigLIP initial temperature/bias (Zhai et al., 2023: scale=log(10), bias=-10)
    init_logit_scale: float = math.log(10.0)
    init_logit_bias: float = -10.0
    max_logit_scale: float = math.log(100.0)
    init_std: float = 0.02
    # Image preprocessing normalization stored in config for reproducible inference
    image_mean: list[float] = field(default_factory=lambda: [0.5, 0.5, 0.5])
    image_std: list[float] = field(default_factory=lambda: [0.5, 0.5, 0.5])

    vision: VisionEncoderConfig = field(default_factory=VisionEncoderConfig)
    text: TextEncoderConfig = field(default_factory=TextEncoderConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.to_dict()
        if path.suffix in {".yaml", ".yml"}:
            path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        else:
            path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DualEncoderConfig":
        data = dict(data)
        if isinstance(data.get("vision"), dict):
            data["vision"] = VisionEncoderConfig(**data["vision"])
        if isinstance(data.get("text"), dict):
            data["text"] = TextEncoderConfig(**data["text"])
        return cls(**data)

    @classmethod
    def load(cls, path: str | Path) -> "DualEncoderConfig":
        path = Path(path)
        raw = path.read_text(encoding="utf-8")
        if path.suffix in {".yaml", ".yml"}:
            return cls.from_dict(yaml.safe_load(raw))
        return cls.from_dict(json.loads(raw))


def build_embed_config(
    preset: str = "small",
    vocab_size: int = 32768,
    image_size: int | None = None,
    max_text_len: int | None = None,
    pad_token_id: int = 0,
    enable_mrl: bool = True,
) -> DualEncoderConfig:
    """Build a sized ``DualEncoderConfig`` preset matching DeepKedi conventions.

    Presets (at 32K vocab, 256x256 patch-16 -> 256 patches / 64 VLM tokens):
      - ``tiny``  (~6M total; ~3M vision, ~3M text): fast unit-test & smoke runs
      - ``nano``  (~33M total; ~15M vision, ~18M text): ultra-fast local iteration
      - ``small`` (~76M total; ~40M vision, ~36M text): balanced match for DeepKedi-216M
      - ``base``  (~155M total; ~88M vision, ~67M text): higher-capacity match for DeepKedi-404M
    """
    if preset == "tiny":
        img_sz = image_size or 128
        cfg = DualEncoderConfig(
            name="deepkedi-embed-tiny",
            preset="tiny",
            embed_dim=192,
            mrl_dims=[64, 128, 192] if enable_mrl else [192],
            vision=VisionEncoderConfig(
                image_size=img_sz,
                patch_size=16,
                d_model=192,
                n_layers=4,
                n_heads=4,
                head_dim=48,
                intermediate_size=512,
                vlm_feature_layer=-2,
                vlm_pixel_shuffle=2,
            ),
            text=TextEncoderConfig(
                vocab_size=vocab_size,
                d_model=192,
                token_embed_dim=128 if vocab_size > 2048 else None,
                n_layers=3,
                n_heads=4,
                head_dim=48,
                intermediate_size=512,
                max_seq_len=max_text_len or 64,
                pad_token_id=pad_token_id,
            ),
        )
        return cfg

    if preset == "nano":
        img_sz = image_size or 256
        return DualEncoderConfig(
            name="deepkedi-embed-nano",
            preset="nano",
            embed_dim=384,
            mrl_dims=[128, 256, 384] if enable_mrl else [384],
            vision=VisionEncoderConfig(
                image_size=img_sz,
                patch_size=16,
                d_model=384,
                n_layers=8,
                n_heads=6,
                head_dim=64,
                intermediate_size=1024,
                vlm_feature_layer=-2,
                vlm_pixel_shuffle=2,
            ),
            text=TextEncoderConfig(
                vocab_size=vocab_size,
                d_model=384,
                token_embed_dim=192,
                n_layers=6,
                n_heads=6,
                head_dim=64,
                intermediate_size=1024,
                max_seq_len=max_text_len or 128,
                pad_token_id=pad_token_id,
            ),
        )

    if preset == "small":
        img_sz = image_size or 256
        return DualEncoderConfig(
            name="deepkedi-embed-small",
            preset="small",
            embed_dim=512,
            mrl_dims=[128, 256, 384, 512] if enable_mrl else [512],
            vision=VisionEncoderConfig(
                image_size=img_sz,
                patch_size=16,
                d_model=512,
                n_layers=12,
                n_heads=8,
                head_dim=64,
                intermediate_size=1408,
                vlm_feature_layer=-2,
                vlm_pixel_shuffle=2,
            ),
            text=TextEncoderConfig(
                vocab_size=vocab_size,
                d_model=512,
                token_embed_dim=256,
                n_layers=8,
                n_heads=8,
                head_dim=64,
                intermediate_size=1408,
                max_seq_len=max_text_len or 128,
                pad_token_id=pad_token_id,
            ),
        )

    if preset == "base":
        img_sz = image_size or 256
        return DualEncoderConfig(
            name="deepkedi-embed-base",
            preset="base",
            embed_dim=768,
            mrl_dims=[128, 256, 512, 768] if enable_mrl else [768],
            vision=VisionEncoderConfig(
                image_size=img_sz,
                patch_size=16,
                d_model=768,
                n_layers=12,
                n_heads=12,
                head_dim=64,
                intermediate_size=2048,
                vlm_feature_layer=-2,
                vlm_pixel_shuffle=2,
            ),
            text=TextEncoderConfig(
                vocab_size=vocab_size,
                d_model=640,
                token_embed_dim=384,
                n_layers=10,
                n_heads=10,
                head_dim=64,
                intermediate_size=1728,
                max_seq_len=max_text_len or 128,
                pad_token_id=pad_token_id,
            ),
        )

    raise ValueError(f"Unknown embed preset: {preset!r}. Expected one of {EMBED_PRESETS}.")


# ----------------------------------------------------------------------
# Axial 2D Rotary Position Embeddings (NaViT / EVA-02 / Qwen2-VL style)
# ----------------------------------------------------------------------


class RotaryEmbedding2D(nn.Module):
    """Dynamic axial 2D RoPE supporting arbitrary ``(grid_h, grid_w)`` resolutions.

    Splits ``head_dim`` into two equal halves: the first half encodes row (``y``)
    coordinates and the second half encodes column (``x``) coordinates. Because
    tables are built on demand with non-persistent buffers, a Vision Encoder
    trained at 256x256 generalizes directly to 224x224, 384x384, or rectangular
    aspect ratios with zero weight interpolation.
    """

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 4 != 0:
            raise ValueError(f"2D RoPE requires head_dim divisible by 4, got {head_dim}")
        self.head_dim = head_dim
        self.axis_dim = head_dim // 2
        half_idx = torch.arange(0, self.axis_dim, 2, dtype=torch.float32)
        inv_freq = 1.0 / (base ** (half_idx / self.axis_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cache_key: tuple[int, int, str] | None = None
        self._cache_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def forward(
        self, grid_h: int, grid_w: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (grid_h, grid_w, str(device))
        if self._cache_key == key and self._cache_tensors is not None:
            return self._cache_tensors

        inv_freq = self.inv_freq.to(device)
        ys = torch.arange(grid_h, device=device, dtype=torch.float32)
        xs = torch.arange(grid_w, device=device, dtype=torch.float32)
        # Flatten in row-major order: [grid_h * grid_w]
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        pos_y = grid_y.reshape(-1)
        pos_x = grid_x.reshape(-1)

        freqs_y = torch.outer(pos_y, inv_freq)
        freqs_x = torch.outer(pos_x, inv_freq)
        emb_y = torch.cat([freqs_y, freqs_y], dim=-1)  # [N, axis_dim]
        emb_x = torch.cat([freqs_x, freqs_x], dim=-1)  # [N, axis_dim]

        tensors = (emb_y.cos(), emb_y.sin(), emb_x.cos(), emb_x.sin())
        self._cache_key = key
        self._cache_tensors = tensors
        return tensors


def apply_rope_2d(
    x: torch.Tensor,
    cos_y: torch.Tensor,
    sin_y: torch.Tensor,
    cos_x: torch.Tensor,
    sin_x: torch.Tensor,
) -> torch.Tensor:
    """Apply axial 2D RoPE to tensor of shape ``[B, H, N, D]``."""
    half_d = x.shape[-1] // 2
    x_y = apply_rope(x[..., :half_d], cos_y, sin_y)
    x_x = apply_rope(x[..., half_d:], cos_x, sin_x)
    return torch.cat([x_y, x_x], dim=-1)


# ----------------------------------------------------------------------
# Shared Bidirectional Transformer Blocks & MAP Pooling
# ----------------------------------------------------------------------


class BidirectionalAttention(nn.Module):
    """ROCm-friendly bidirectional multi-head self-attention with QK-Norm and 1D/2D RoPE."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        qk_norm: bool = True,
        rms_norm_eps: float = 1e-6,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.inner_dim = n_heads * head_dim
        self.dropout = dropout

        self.q_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.o_proj = nn.Linear(self.inner_dim, d_model, bias=False)

        self.q_norm = RMSNorm(head_dim, eps=rms_norm_eps) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(head_dim, eps=rms_norm_eps) if qk_norm else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        rope_1d: tuple[torch.Tensor, torch.Tensor] | None = None,
        rope_2d: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        if rope_2d is not None:
            cos_y, sin_y, cos_x, sin_x = rope_2d
            q = apply_rope_2d(q, cos_y, sin_y, cos_x, sin_x)
            k = apply_rope_2d(k, cos_y, sin_y, cos_x, sin_x)
        elif rope_1d is not None:
            cos, sin = rope_1d
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        drop_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.inner_dim)
        return self.o_proj(out)


class EncoderBlock(nn.Module):
    """Pre-RMSNorm Bidirectional Transformer block (Attention + SwiGLU)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        intermediate_size: int,
        qk_norm: bool = True,
        rms_norm_eps: float = 1e-6,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(d_model, eps=rms_norm_eps)
        self.attn = BidirectionalAttention(
            d_model=d_model,
            n_heads=n_heads,
            head_dim=head_dim,
            qk_norm=qk_norm,
            rms_norm_eps=rms_norm_eps,
            dropout=dropout,
        )
        self.ffn_norm = RMSNorm(d_model, eps=rms_norm_eps)
        self.ffn = SwiGLU(d_model, intermediate_size, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope_1d: tuple[torch.Tensor, torch.Tensor] | None = None,
        rope_2d: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), rope_1d=rope_1d, rope_2d=rope_2d, attn_mask=attn_mask)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class MultiheadAttentionPooler(nn.Module):
    """SigLIP-style Multihead Attention Pooling (MAP) head.

    Uses a learned latent probe token attending over all visual patches or valid
    text tokens followed by a residual SwiGLU refinement. Keeping pooling in this
    dedicated head lets the encoder's patch tokens stay spatially rich for Phase-2
    multimodal LLM conditioning while producing sharp global embeddings.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        intermediate_size: int,
        qk_norm: bool = True,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.inner_dim = n_heads * head_dim

        self.probe = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.kv_norm = RMSNorm(d_model, eps=rms_norm_eps)
        self.q_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.o_proj = nn.Linear(self.inner_dim, d_model, bias=False)
        self.q_norm = RMSNorm(head_dim, eps=rms_norm_eps) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(head_dim, eps=rms_norm_eps) if qk_norm else nn.Identity()

        self.ffn_norm = RMSNorm(d_model, eps=rms_norm_eps)
        self.ffn = SwiGLU(d_model, intermediate_size, dropout=0.0)
        self.out_norm = RMSNorm(d_model, eps=rms_norm_eps)

    def forward(
        self,
        tokens: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pool ``[B, N, D]`` tokens into ``[B, D]``."""
        bsz, seq_len, _ = tokens.shape
        q_in = self.probe.expand(bsz, -1, -1)  # [B, 1, D]
        kv_in = self.kv_norm(tokens)

        q = self.q_proj(q_in).view(bsz, 1, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(bsz, 1, self.inner_dim)
        h = q_in + self.o_proj(out)
        h = h + self.ffn(self.ffn_norm(h))
        return self.out_norm(h).squeeze(1)


# ----------------------------------------------------------------------
# Vision & Text Encoders
# ----------------------------------------------------------------------


@dataclass
class VisionEncoderOutput:
    """Outputs of ``DeepKediVisionEncoder`` serving both Embeddings and Phase-2 VLM."""

    patch_tokens: torch.Tensor  # [B, H_p * W_p, d_vision] (post final_norm)
    grid_size: tuple[int, int]  # (H_p, W_p)
    pooled_embed: torch.Tensor  # [B, embed_dim], L2-normalized
    hidden_states: list[torch.Tensor] | None = None  # Per-layer [B, N, d_vision] if requested


@dataclass
class TextEncoderOutput:
    """Outputs of ``DeepKediTextEncoder``."""

    token_features: torch.Tensor  # [B, T, d_text]
    pooled_embed: torch.Tensor  # [B, embed_dim], L2-normalized


class DeepKediVisionEncoder(nn.Module):
    """VLM-ready Vision Transformer with 2D-RoPE, QK-Norm, SwiGLU, and MAP pooling."""

    def __init__(
        self,
        cfg: VisionEncoderConfig,
        embed_dim: int,
        init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_dim = embed_dim
        self.grad_checkpointing = False

        self.patch_embed = nn.Conv2d(
            in_channels=cfg.in_channels,
            out_channels=cfg.d_model,
            kernel_size=cfg.patch_size,
            stride=cfg.patch_size,
            bias=True,
        )
        self.patch_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.rope_2d = RotaryEmbedding2D(cfg.head_dim, base=cfg.rope_theta)

        self.layers = nn.ModuleList(
            [
                EncoderBlock(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    head_dim=cfg.head_dim,
                    intermediate_size=cfg.intermediate_size,
                    qk_norm=cfg.qk_norm,
                    rms_norm_eps=cfg.rms_norm_eps,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)

        if cfg.pooling == "map":
            self.pooler: nn.Module | None = MultiheadAttentionPooler(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                head_dim=cfg.head_dim,
                intermediate_size=cfg.intermediate_size,
                qk_norm=cfg.qk_norm,
                rms_norm_eps=cfg.rms_norm_eps,
            )
        else:
            self.pooler = None

        self.head_proj = nn.Linear(cfg.d_model, embed_dim, bias=False)
        self._init_weights(init_std)

    def _init_weights(self, std: float) -> None:
        res_std = std / math.sqrt(2.0 * max(self.cfg.n_layers, 1))
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear):
                s = res_std if name.endswith(("o_proj", "w_down")) else std
                nn.init.normal_(mod.weight, mean=0.0, std=s)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Conv2d):
                fan_in = mod.in_channels * mod.kernel_size[0] * mod.kernel_size[1]
                nn.init.normal_(mod.weight, mean=0.0, std=1.0 / math.sqrt(fan_in))
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

    def forward(
        self,
        pixel_values: torch.Tensor,
        return_hidden_states: bool = False,
        normalize: bool = True,
    ) -> VisionEncoderOutput:
        """Encode RGB images ``[B, C, H, W]`` into spatial patch tokens & global embedding."""
        if pixel_values.ndim != 4:
            raise ValueError(f"Expected 4D pixel_values [B, C, H, W], got {tuple(pixel_values.shape)}")
        _, _, h_img, w_img = pixel_values.shape
        ps = self.cfg.patch_size
        if h_img % ps != 0 or w_img % ps != 0:
            raise ValueError(
                f"Image dimensions ({h_img}, {w_img}) must be divisible by patch_size={ps}"
            )

        x = self.patch_embed(pixel_values)  # [B, D, H_p, W_p]
        grid_h, grid_w = x.shape[2], x.shape[3]
        x = x.flatten(2).transpose(1, 2).contiguous()  # [B, N, D]
        x = self.patch_norm(x)

        rope_2d = self.rope_2d(grid_h, grid_w, device=x.device)
        hidden_states: list[torch.Tensor] | None = [] if return_hidden_states else None

        for layer in self.layers:
            if self.grad_checkpointing and self.training:
                def _fn(inp: torch.Tensor, _layer=layer):
                    return _layer(inp, rope_2d=rope_2d)

                x = grad_ckpt(_fn, x, use_reentrant=False)
            else:
                x = layer(x, rope_2d=rope_2d)
            if hidden_states is not None:
                hidden_states.append(x)

        patch_tokens = self.final_norm(x)

        if self.pooler is not None:
            pooled = self.pooler(patch_tokens)
        else:
            pooled = patch_tokens.mean(dim=1)

        proj = self.head_proj(pooled)
        if normalize:
            proj = F.normalize(proj.float(), p=2, dim=-1).to(proj.dtype)

        return VisionEncoderOutput(
            patch_tokens=patch_tokens,
            grid_size=(grid_h, grid_w),
            pooled_embed=proj,
            hidden_states=hidden_states,
        )

    def get_vlm_features(
        self,
        pixel_values: torch.Tensor,
        layer_idx: int | None = None,
        pixel_shuffle: int | None = None,
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        """Extract spatial visual tokens ready for a Phase-2 DeepKedi-VL projector.

        Supports optional ``pixel_shuffle`` spatial compression (e.g. 2x2 merges
        ``[B, 16*16, D]`` -> ``[B, 8*8, 4*D]``), matching Qwen2-VL / InternVL / SmolVLM
        so DeepKedi-216M only spends 64 context tokens per 256x256 image.
        """
        idx = self.cfg.vlm_feature_layer if layer_idx is None else layer_idx
        need_hs = idx != -1
        out = self.forward(pixel_values, return_hidden_states=need_hs, normalize=False)
        if need_hs and out.hidden_states is not None:
            feats = self.final_norm(out.hidden_states[idx])
        else:
            feats = out.patch_tokens

        gh, gw = out.grid_size
        ps = self.cfg.vlm_pixel_shuffle if pixel_shuffle is None else pixel_shuffle
        if ps > 1:
            if gh % ps != 0 or gw % ps != 0:
                raise ValueError(
                    f"Grid ({gh}, {gw}) is not divisible by pixel_shuffle={ps}"
                )
            bsz, _, dim = feats.shape
            feats = feats.view(bsz, gh, gw, dim)
            feats = feats.view(bsz, gh // ps, ps, gw // ps, ps, dim)
            feats = feats.permute(0, 1, 3, 2, 4, 5).contiguous()
            feats = feats.view(bsz, (gh // ps) * (gw // ps), dim * ps * ps)
            gh, gw = gh // ps, gw // ps
        return feats, (gh, gw)


class DeepKediTextEncoder(nn.Module):
    """Bidirectional text encoder sharing DeepKedi's BPE tokenizer & Transformer blocks."""

    def __init__(
        self,
        cfg: TextEncoderConfig,
        embed_dim: int,
        init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_dim = embed_dim
        self.grad_checkpointing = False

        if cfg.token_embed_dim is not None and cfg.token_embed_dim != cfg.d_model:
            self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.token_embed_dim, padding_idx=cfg.pad_token_id)
            self.embed_proj: nn.Module = nn.Linear(cfg.token_embed_dim, cfg.d_model, bias=False)
        else:
            self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_token_id)
            self.embed_proj = nn.Identity()

        self.embed_drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else nn.Identity()
        self.rope_1d = RotaryEmbedding(cfg.head_dim, max_seq_len=cfg.max_seq_len, base=cfg.rope_theta)

        self.layers = nn.ModuleList(
            [
                EncoderBlock(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    head_dim=cfg.head_dim,
                    intermediate_size=cfg.intermediate_size,
                    qk_norm=cfg.qk_norm,
                    rms_norm_eps=cfg.rms_norm_eps,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)

        if cfg.pooling == "map":
            self.pooler: nn.Module | None = MultiheadAttentionPooler(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                head_dim=cfg.head_dim,
                intermediate_size=cfg.intermediate_size,
                qk_norm=cfg.qk_norm,
                rms_norm_eps=cfg.rms_norm_eps,
            )
        else:
            self.pooler = None

        self.head_proj = nn.Linear(cfg.d_model, embed_dim, bias=False)
        self._init_weights(init_std)

    def _init_weights(self, std: float) -> None:
        res_std = std / math.sqrt(2.0 * max(self.cfg.n_layers, 1))
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear):
                s = res_std if name.endswith(("o_proj", "w_down")) else std
                nn.init.normal_(mod.weight, mean=0.0, std=s)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=std)
                if mod.padding_idx is not None:
                    with torch.no_grad():
                        mod.weight[mod.padding_idx].zero_()

    def resize_token_embeddings(self, new_vocab_size: int) -> None:
        """Resize text vocabulary cleanly when switching tokenizers."""
        old_vocab, emb_dim = self.embed_tokens.weight.shape
        if new_vocab_size == old_vocab:
            return
        dev = self.embed_tokens.weight.device
        dt = self.embed_tokens.weight.dtype
        new_emb = nn.Embedding(
            new_vocab_size, emb_dim, padding_idx=self.cfg.pad_token_id, device=dev, dtype=dt
        )
        with torch.no_grad():
            n_copy = min(old_vocab, new_vocab_size)
            new_emb.weight[:n_copy].copy_(self.embed_tokens.weight[:n_copy])
            if new_vocab_size > old_vocab:
                mean_vec = self.embed_tokens.weight.mean(dim=0, keepdim=True)
                noise = torch.randn(new_vocab_size - old_vocab, emb_dim, device=dev, dtype=dt) * 0.01
                new_emb.weight[old_vocab:].copy_(mean_vec + noise)
            if new_emb.padding_idx is not None and new_emb.padding_idx < new_vocab_size:
                new_emb.weight[new_emb.padding_idx].zero_()
        self.embed_tokens = new_emb
        self.cfg.vocab_size = new_vocab_size

    def _build_sdpa_mask(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Return ``(sdpa_mask [B, 1, 1, T] | None, valid_mask [B, T] bool)``."""
        if attention_mask is None:
            valid = input_ids != self.cfg.pad_token_id
        else:
            valid = attention_mask.to(torch.bool)

        # Ensure every sequence has at least 1 valid token to prevent NaN softmax
        empty_rows = ~valid.any(dim=-1)
        if empty_rows.any():
            valid = valid.clone()
            valid[empty_rows, 0] = True

        if valid.all():
            return None, valid
        return valid[:, None, None, :], valid

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        normalize: bool = True,
    ) -> TextEncoderOutput:
        bsz, seq_len = input_ids.shape
        sdpa_mask, valid_mask = self._build_sdpa_mask(input_ids, attention_mask)

        x = self.embed_drop(self.embed_proj(self.embed_tokens(input_ids)))
        rope_1d = self.rope_1d(seq_len, offset=0, device=x.device)

        for layer in self.layers:
            if self.grad_checkpointing and self.training:
                def _fn(inp: torch.Tensor, _layer=layer):
                    return _layer(inp, rope_1d=rope_1d, attn_mask=sdpa_mask)

                x = grad_ckpt(_fn, x, use_reentrant=False)
            else:
                x = layer(x, rope_1d=rope_1d, attn_mask=sdpa_mask)

        token_features = self.final_norm(x)

        if self.pooler is not None:
            pooled = self.pooler(token_features, attn_mask=sdpa_mask)
        else:
            weights = valid_mask.unsqueeze(-1).to(token_features.dtype)
            pooled = (token_features * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)

        proj = self.head_proj(pooled)
        if normalize:
            proj = F.normalize(proj.float(), p=2, dim=-1).to(proj.dtype)

        return TextEncoderOutput(token_features=token_features, pooled_embed=proj)


# ----------------------------------------------------------------------
# SigLIP + MRL + Distillation Losses & Dual-Encoder Model
# ----------------------------------------------------------------------


def compute_siglip_loss(
    image_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    logit_scale: torch.Tensor,
    logit_bias: torch.Tensor,
    positive_mask: torch.Tensor | None = None,
    max_logit_scale: float = math.log(100.0),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pairwise sigmoid contrastive loss (Zhai et al., 2023 - SigLIP).

    Returns ``(loss, logits_per_image)`` computed in fp32 for ROCm/bf16 stability.
    """
    img = F.normalize(image_embeds.float(), p=2, dim=-1)
    txt = F.normalize(text_embeds.float(), p=2, dim=-1)
    scale = logit_scale.float().clamp(max=max_logit_scale).exp()
    logits = (img @ txt.T) * scale + logit_bias.float()

    bsz = logits.size(0)
    if positive_mask is None:
        targets = 2.0 * torch.eye(bsz, device=logits.device, dtype=torch.float32) - 1.0
    else:
        targets = 2.0 * positive_mask.to(device=logits.device, dtype=torch.float32) - 1.0

    loss = -F.logsigmoid(targets * logits).sum() / max(bsz, 1)
    return loss, logits


def compute_mrl_siglip_loss(
    image_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    logit_scale: torch.Tensor,
    logit_bias: torch.Tensor,
    mrl_dims: Sequence[int] | None = None,
    positive_mask: torch.Tensor | None = None,
    max_logit_scale: float = math.log(100.0),
) -> tuple[torch.Tensor, torch.Tensor]:
    """SigLIP loss with optional Matryoshka Representation Learning across nested prefixes."""
    full_dim = image_embeds.size(-1)
    full_loss, full_logits = compute_siglip_loss(
        image_embeds,
        text_embeds,
        logit_scale,
        logit_bias,
        positive_mask=positive_mask,
        max_logit_scale=max_logit_scale,
    )
    if not mrl_dims:
        return full_loss, full_logits

    sub_dims = [d for d in mrl_dims if 0 < d < full_dim]
    if not sub_dims:
        return full_loss, full_logits

    sub_losses: list[torch.Tensor] = []
    for d in sub_dims:
        sub_loss, _ = compute_siglip_loss(
            image_embeds[:, :d],
            text_embeds[:, :d],
            logit_scale,
            logit_bias,
            positive_mask=positive_mask,
            max_logit_scale=max_logit_scale,
        )
        sub_losses.append(sub_loss)
    # Give full embed_dim 50% weight so tail dimensions aren't starved vs prefix dims
    return 0.5 * full_loss + 0.5 * torch.stack(sub_losses).mean(), full_logits


def compute_distillation_loss(
    student_img: torch.Tensor,
    student_txt: torch.Tensor,
    teacher_img: torch.Tensor,
    teacher_txt: torch.Tensor,
    temperature: float = 0.05,
    rel_weight: float = 1.0,
    feat_weight: float = 0.5,
    img_proj: nn.Module | None = None,
    txt_proj: nn.Module | None = None,
) -> torch.Tensor:
    """Dimension-agnostic relational + optional feature-space teacher distillation.

    - Relational KL distillation transfers cross-modal (I2T, T2I) and intra-modal
      (I2I, T2T) similarity geometry from any CLIP/SigLIP teacher regardless of
      embedding dimension.
    - Feature cosine distillation pulls student vectors directly into teacher space
      (directly if dims match, or via lightweight training-only linear adapters).
    """
    s_img = F.normalize(student_img.float(), p=2, dim=-1)
    s_txt = F.normalize(student_txt.float(), p=2, dim=-1)
    t_img = F.normalize(teacher_img.detach().float(), p=2, dim=-1)
    t_txt = F.normalize(teacher_txt.detach().float(), p=2, dim=-1)

    total = s_img.new_zeros(())

    if rel_weight > 0.0 and s_img.size(0) > 1:
        inv_t = 1.0 / max(temperature, 1e-4)

        def _kl(s_sim: torch.Tensor, t_sim: torch.Tensor) -> torch.Tensor:
            t_probs = F.softmax(t_sim * inv_t, dim=-1)
            s_log_probs = F.log_softmax(s_sim * inv_t, dim=-1)
            return F.kl_div(s_log_probs, t_probs, reduction="batchmean")

        s_i2t = s_img @ s_txt.T
        t_i2t = t_img @ t_txt.T
        rel_terms = [_kl(s_i2t, t_i2t), _kl(s_i2t.T, t_i2t.T)]

        # Strip self-similarity diagonal (1.0) on intra-modal matrices into [B, B-1]
        # so softmax captures true neighborhood structure without 0 * (-inf) NaNs in kl_div
        bsz = s_img.size(0)
        if bsz > 2:
            off_diag = ~torch.eye(bsz, device=s_img.device, dtype=torch.bool)
            s_i2i = (s_img @ s_img.T)[off_diag].view(bsz, bsz - 1)
            t_i2i = (t_img @ t_img.T)[off_diag].view(bsz, bsz - 1)
            s_t2t = (s_txt @ s_txt.T)[off_diag].view(bsz, bsz - 1)
            t_t2t = (t_txt @ t_txt.T)[off_diag].view(bsz, bsz - 1)
            rel_terms.extend([_kl(s_i2i, t_i2i), _kl(s_t2t, t_t2t)])

        rel_loss = torch.stack(rel_terms).mean()
        total = total + rel_weight * rel_loss

    if feat_weight > 0.0:
        if img_proj is not None and txt_proj is not None:
            p_img = F.normalize(img_proj(s_img.to(img_proj.weight.dtype)).float(), p=2, dim=-1)
            p_txt = F.normalize(txt_proj(s_txt.to(txt_proj.weight.dtype)).float(), p=2, dim=-1)
            feat_loss = 0.5 * (
                (1.0 - (p_img * t_img).sum(dim=-1)).mean()
                + (1.0 - (p_txt * t_txt).sum(dim=-1)).mean()
            )
            total = total + feat_weight * feat_loss
        elif s_img.size(-1) == t_img.size(-1):
            feat_loss = 0.5 * (
                (1.0 - (s_img * t_img).sum(dim=-1)).mean()
                + (1.0 - (s_txt * t_txt).sum(dim=-1)).mean()
            )
            total = total + feat_weight * feat_loss

    return total


@dataclass
class DualEncoderOutput:
    image_embeds: torch.Tensor  # [B, embed_dim]
    text_embeds: torch.Tensor  # [B, embed_dim]
    patch_tokens: torch.Tensor  # [B, N_patches, d_vision]
    logits_per_image: torch.Tensor | None = None
    loss: torch.Tensor | None = None
    siglip_loss: torch.Tensor | None = None
    distill_loss: torch.Tensor | None = None


class DeepKediDualEncoder(nn.Module):
    """Unified DeepKedi Image/Text Dual-Encoder (SigLIP + MRL + VLM-ready Vision Backbone)."""

    def __init__(self, cfg: DualEncoderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.vision = DeepKediVisionEncoder(cfg.vision, embed_dim=cfg.embed_dim, init_std=cfg.init_std)
        self.text = DeepKediTextEncoder(cfg.text, embed_dim=cfg.embed_dim, init_std=cfg.init_std)

        self.logit_scale = nn.Parameter(torch.tensor(float(cfg.init_logit_scale), dtype=torch.float32))
        self.logit_bias = nn.Parameter(torch.tensor(float(cfg.init_logit_bias), dtype=torch.float32))

    def set_grad_checkpointing(self, enabled: bool = True) -> None:
        self.vision.grad_checkpointing = enabled
        self.text.grad_checkpointing = enabled

    def encode_image(
        self,
        pixel_values: torch.Tensor,
        dim: int | None = None,
        normalize: bool = True,
        return_patch_tokens: bool = False,
    ) -> torch.Tensor | VisionEncoderOutput:
        out = self.vision(pixel_values, return_hidden_states=False, normalize=normalize)
        emb = out.pooled_embed
        if dim is not None and dim < emb.size(-1):
            emb = emb[:, :dim]
            if normalize:
                emb = F.normalize(emb.float(), p=2, dim=-1).to(emb.dtype)
        if return_patch_tokens:
            return VisionEncoderOutput(
                patch_tokens=out.patch_tokens,
                grid_size=out.grid_size,
                pooled_embed=emb,
                hidden_states=out.hidden_states,
            )
        return emb

    def encode_text(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        dim: int | None = None,
        normalize: bool = True,
    ) -> torch.Tensor:
        out = self.text(input_ids, attention_mask=attention_mask, normalize=normalize)
        emb = out.pooled_embed
        if dim is not None and dim < emb.size(-1):
            emb = emb[:, :dim]
            if normalize:
                emb = F.normalize(emb.float(), p=2, dim=-1).to(emb.dtype)
        return emb

    def compute_loss_from_embeddings(
        self,
        image_embeds: torch.Tensor,
        text_embeds: torch.Tensor,
        positive_mask: torch.Tensor | None = None,
        teacher_image_embeds: torch.Tensor | None = None,
        teacher_text_embeds: torch.Tensor | None = None,
        distill_weight: float = 0.0,
        distill_temp: float = 0.05,
        distill_rel_weight: float = 1.0,
        distill_feat_weight: float = 0.5,
        teacher_img_proj: nn.Module | None = None,
        teacher_txt_proj: nn.Module | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Compute total (SigLIP + MRL + optional teacher distillation) loss from embeddings.

        Exposed separately so ``GradCache`` can run exact large-batch contrastive
        losses on detached embedding caches within 15.4 GB local VRAM.
        """
        siglip_loss, logits = compute_mrl_siglip_loss(
            image_embeds=image_embeds,
            text_embeds=text_embeds,
            logit_scale=self.logit_scale,
            logit_bias=self.logit_bias,
            mrl_dims=self.cfg.mrl_dims,
            positive_mask=positive_mask,
            max_logit_scale=self.cfg.max_logit_scale,
        )
        distill_loss: torch.Tensor | None = None
        total = siglip_loss

        if (
            distill_weight > 0.0
            and teacher_image_embeds is not None
            and teacher_text_embeds is not None
        ):
            distill_loss = compute_distillation_loss(
                student_img=image_embeds,
                student_txt=text_embeds,
                teacher_img=teacher_image_embeds,
                teacher_txt=teacher_text_embeds,
                temperature=distill_temp,
                rel_weight=distill_rel_weight,
                feat_weight=distill_feat_weight,
                img_proj=teacher_img_proj,
                txt_proj=teacher_txt_proj,
            )
            total = total + distill_weight * distill_loss

        return total, siglip_loss, distill_loss, logits

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        compute_loss: bool = True,
        positive_mask: torch.Tensor | None = None,
        teacher_image_embeds: torch.Tensor | None = None,
        teacher_text_embeds: torch.Tensor | None = None,
        distill_weight: float = 0.0,
        distill_temp: float = 0.05,
        distill_rel_weight: float = 1.0,
        distill_feat_weight: float = 0.5,
        teacher_img_proj: nn.Module | None = None,
        teacher_txt_proj: nn.Module | None = None,
    ) -> DualEncoderOutput:
        vis_out = self.vision(pixel_values, return_hidden_states=False, normalize=True)
        txt_out = self.text(input_ids, attention_mask=attention_mask, normalize=True)

        if not compute_loss:
            scale = self.logit_scale.float().clamp(max=self.cfg.max_logit_scale).exp()
            logits = (vis_out.pooled_embed.float() @ txt_out.pooled_embed.float().T) * scale + self.logit_bias.float()
            return DualEncoderOutput(
                image_embeds=vis_out.pooled_embed,
                text_embeds=txt_out.pooled_embed,
                patch_tokens=vis_out.patch_tokens,
                logits_per_image=logits,
            )

        total, siglip_loss, distill_loss, logits = self.compute_loss_from_embeddings(
            image_embeds=vis_out.pooled_embed,
            text_embeds=txt_out.pooled_embed,
            positive_mask=positive_mask,
            teacher_image_embeds=teacher_image_embeds,
            teacher_text_embeds=teacher_text_embeds,
            distill_weight=distill_weight,
            distill_temp=distill_temp,
            distill_rel_weight=distill_rel_weight,
            distill_feat_weight=distill_feat_weight,
            teacher_img_proj=teacher_img_proj,
            teacher_txt_proj=teacher_txt_proj,
        )
        return DualEncoderOutput(
            image_embeds=vis_out.pooled_embed,
            text_embeds=txt_out.pooled_embed,
            patch_tokens=vis_out.patch_tokens,
            logits_per_image=logits,
            loss=total,
            siglip_loss=siglip_loss,
            distill_loss=distill_loss,
        )

    def count_parameters(self) -> dict[str, int]:
        vis = sum(p.numel() for p in self.vision.parameters())
        txt_all = sum(p.numel() for p in self.text.parameters())
        txt_emb = self.text.embed_tokens.weight.numel()
        total = sum(p.numel() for p in self.parameters())
        return {
            "total": total,
            "vision": vis,
            "text": txt_all,
            "text_non_embedding": txt_all - txt_emb,
            "text_embedding": txt_emb,
        }


def summarize_embed_presets(vocab_size: int = 32768) -> list[dict[str, Any]]:
    """Return exact parameter & VLM-token breakdown across all embedding presets."""
    rows: list[dict[str, Any]] = []
    for preset in EMBED_PRESETS:
        cfg = build_embed_config(preset=preset, vocab_size=vocab_size)
        model = DeepKediDualEncoder(cfg)
        counts = model.count_parameters()
        rows.append(
            {
                "preset": preset,
                "image_size": cfg.vision.image_size,
                "patches": cfg.vision.num_patches,
                "vlm_tokens": cfg.vision.num_vlm_tokens,
                "embed_dim": cfg.embed_dim,
                "mrl_dims": cfg.mrl_dims,
                "total_params_M": round(counts["total"] / 1e6, 2),
                "vision_params_M": round(counts["vision"] / 1e6, 2),
                "text_params_M": round(counts["text"] / 1e6, 2),
                "bf16_mb": round((counts["total"] * 2.0) / (1024 * 1024), 1),
            }
        )
    return rows


# ----------------------------------------------------------------------
# Checkpoint Save / Load (Safetensors + JSON Config)
# ----------------------------------------------------------------------


def save_embed_checkpoint(
    model: DeepKediDualEncoder,
    save_dir: str | Path,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Save ``DeepKediDualEncoder`` weights (safetensors) + ``embed_config.json``."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    model.cfg.save(save_dir / "embed_config.json")

    state: dict[str, torch.Tensor] = {}
    seen_ptrs: set[int] = set()
    for k, v in model.state_dict().items():
        t = v.detach().cpu().contiguous()
        if t.data_ptr() in seen_ptrs:
            t = t.clone()
        seen_ptrs.add(t.data_ptr())
        state[k] = t

    save_safetensors(state, str(save_dir / "model.safetensors"))
    if extra_meta:
        (save_dir / "meta.json").write_text(json.dumps(extra_meta, indent=2), encoding="utf-8")
    return save_dir


def load_embed_checkpoint(
    ckpt_dir: str | Path,
    device: torch.device | str = "cpu",
) -> DeepKediDualEncoder:
    """Load ``DeepKediDualEncoder`` from ``embed_config.json`` + ``model.safetensors``."""
    ckpt_dir = Path(ckpt_dir)
    cfg = DualEncoderConfig.load(ckpt_dir / "embed_config.json")
    model = DeepKediDualEncoder(cfg)
    state = load_safetensors(str(ckpt_dir / "model.safetensors"))
    model.load_state_dict(state, strict=True)
    return model.to(device)
