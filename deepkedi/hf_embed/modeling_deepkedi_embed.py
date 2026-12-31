"""Self-contained Hugging Face Transformers implementation of DeepKedi Dual-Encoder Embeddings.

Compatible with ``AutoModel.from_pretrained(..., trust_remote_code=True)`` with
zero weight conversion against native ``deepkedi.models.embeddings.DeepKediDualEncoder``:

  - ``DeepKediVisionEncoder``: Axial 2D-RoPE ViT (arbitrary resolutions/aspect ratios),
    QK-Norm, SwiGLU, SigLIP-style Multihead Attention Pooling (MAP), and VLM-ready
    spatial patch extraction via ``get_vlm_features(...)``.
  - ``DeepKediTextEncoder``: Bidirectional Transformer with 1D-RoPE, QK-Norm, SwiGLU,
    factorized token embeddings (32K BPE), and masked MAP pooling.
  - ``DeepKediEmbedModel``: Joint image/text embeddings, Matryoshka (MRL) truncation
    (``truncate_dim`` in ``[128, 256, 512, 768]``), calibrated SigLIP similarity logits,
    and built-in pure-PyTorch image preprocessing.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.utils import ModelOutput

from .configuration_deepkedi_embed import DeepKediEmbedConfig

try:
    from PIL import Image as PILImage
except ImportError:  # pragma: no cover
    PILImage = None  # type: ignore[assignment]


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with fp32 variance accumulation."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


class SwiGLU(nn.Module):
    """Gated SwiGLU Feed-Forward Network."""

    def __init__(self, d_model: int, intermediate_size: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * intermediate_size, bias=False)
        self.w_down = nn.Linear(intermediate_size, d_model, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.dropout(self.w_down(F.silu(gate) * up))


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embedding to tensor of shape ``[B, H, T, D]``."""
    orig_dtype = x.dtype
    if cos.ndim == 2:
        cos = cos.unsqueeze(0).unsqueeze(0).to(torch.float32)
        sin = sin.unsqueeze(0).unsqueeze(0).to(torch.float32)
    else:
        cos = cos.unsqueeze(1).to(torch.float32)
        sin = sin.unsqueeze(1).to(torch.float32)
    xf = x.float()
    half = xf.shape[-1] // 2
    x1, x2 = xf[..., :half], xf[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    out = xf * cos + rotated * sin
    return out.to(orig_dtype)


def _apply_rope_2d(
    x: torch.Tensor,
    cos_y: torch.Tensor,
    sin_y: torch.Tensor,
    cos_x: torch.Tensor,
    sin_x: torch.Tensor,
) -> torch.Tensor:
    """Apply axial 2D RoPE to tensor of shape ``[B, H, N, D]``."""
    half_d = x.shape[-1] // 2
    x_y = _apply_rope(x[..., :half_d], cos_y, sin_y)
    x_x = _apply_rope(x[..., half_d:], cos_x, sin_x)
    return torch.cat([x_y, x_x], dim=-1)


class RotaryEmbedding(nn.Module):
    """1D Rotary Positional Embeddings with lazy cache for meta-device / device_map safety."""

    def __init__(self, dim: int, max_seq_len: int = 128, base: float = 10000.0) -> None:
        super().__init__()
        self.dim = int(dim)
        self.base = float(base)
        self.init_max_seq_len = int(max_seq_len)
        self._max_cached = 0
        self.register_buffer("cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        half_idx = torch.arange(0, self.dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (self.base ** (half_idx / self.dim))
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.cos_cached = emb.cos()
        self.sin_cached = emb.sin()
        self._max_cached = seq_len

    def forward(
        self, seq_len: int, offset: int = 0, device: torch.device | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev = device or self.cos_cached.device
        needed = seq_len + offset
        if needed > self._max_cached or self.cos_cached.numel() == 0 or self.cos_cached.device != dev:
            self._build_cache(max(needed, self._max_cached * 2, self.init_max_seq_len, 256), device=dev)
        return self.cos_cached[offset : offset + seq_len], self.sin_cached[offset : offset + seq_len]


class RotaryEmbedding2D(nn.Module):
    """Dynamic axial 2D RoPE supporting arbitrary ``(grid_h, grid_w)`` resolutions."""

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 4 != 0:
            raise ValueError(f"2D RoPE requires head_dim divisible by 4, got {head_dim}")
        self.head_dim = int(head_dim)
        self.axis_dim = self.head_dim // 2
        self.base = float(base)
        self._cache_key: tuple[int, int, str] | None = None
        self._cache_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def forward(
        self, grid_h: int, grid_w: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (grid_h, grid_w, str(device))
        if self._cache_key == key and self._cache_tensors is not None:
            return self._cache_tensors

        half_idx = torch.arange(0, self.axis_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (self.base ** (half_idx / self.axis_dim))
        ys = torch.arange(grid_h, device=device, dtype=torch.float32)
        xs = torch.arange(grid_w, device=device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        freqs_y = torch.outer(grid_y.reshape(-1), inv_freq)
        freqs_x = torch.outer(grid_x.reshape(-1), inv_freq)
        emb_y = torch.cat([freqs_y, freqs_y], dim=-1)
        emb_x = torch.cat([freqs_x, freqs_x], dim=-1)

        tensors = (emb_y.cos(), emb_y.sin(), emb_x.cos(), emb_x.sin())
        self._cache_key = key
        self._cache_tensors = tensors
        return tensors


class BidirectionalAttention(nn.Module):
    """Bidirectional multi-head self-attention with QK-Norm and 1D/2D RoPE."""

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
            q = _apply_rope_2d(q, cos_y, sin_y, cos_x, sin_x)
            k = _apply_rope_2d(k, cos_y, sin_y, cos_x, sin_x)
        elif rope_1d is not None:
            cos, sin = rope_1d
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)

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
    """SigLIP-style Multihead Attention Pooling (MAP) head."""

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
        self, tokens: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        bsz, seq_len, _ = tokens.shape
        q_in = self.probe.expand(bsz, -1, -1)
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


class DeepKediVisionEncoder(nn.Module):
    """VLM-ready Vision Transformer with axial 2D-RoPE, QK-Norm, SwiGLU, and MAP pooling."""

    def __init__(self, vcfg: dict[str, Any], embed_dim: int) -> None:
        super().__init__()
        self.vcfg = dict(vcfg)
        self.embed_dim = int(embed_dim)
        self.patch_size = int(vcfg["patch_size"])
        d_model = int(vcfg["d_model"])
        n_layers = int(vcfg["n_layers"])
        n_heads = int(vcfg["n_heads"])
        head_dim = int(vcfg["head_dim"])
        intermediate_size = int(vcfg["intermediate_size"])
        qk_norm = bool(vcfg.get("qk_norm", True))
        rms_norm_eps = float(vcfg.get("rms_norm_eps", 1e-6))
        dropout = float(vcfg.get("dropout", 0.0))

        self.patch_embed = nn.Conv2d(
            in_channels=int(vcfg.get("in_channels", 3)),
            out_channels=d_model,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            bias=True,
        )
        self.patch_norm = RMSNorm(d_model, eps=rms_norm_eps)
        self.rope_2d = RotaryEmbedding2D(head_dim, base=float(vcfg.get("rope_theta", 10000.0)))

        self.layers = nn.ModuleList(
            [
                EncoderBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    head_dim=head_dim,
                    intermediate_size=intermediate_size,
                    qk_norm=qk_norm,
                    rms_norm_eps=rms_norm_eps,
                    dropout=dropout,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model, eps=rms_norm_eps)

        if vcfg.get("pooling", "map") == "map":
            self.pooler: nn.Module | None = MultiheadAttentionPooler(
                d_model=d_model,
                n_heads=n_heads,
                head_dim=head_dim,
                intermediate_size=intermediate_size,
                qk_norm=qk_norm,
                rms_norm_eps=rms_norm_eps,
            )
        else:
            self.pooler = None

        self.head_proj = nn.Linear(d_model, self.embed_dim, bias=False)

    def forward(
        self,
        pixel_values: torch.Tensor,
        return_hidden_states: bool = False,
        normalize: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int], list[torch.Tensor] | None]:
        if pixel_values.ndim != 4:
            raise ValueError(f"Expected 4D pixel_values [B, C, H, W], got {tuple(pixel_values.shape)}")
        _, _, h_img, w_img = pixel_values.shape
        ps = self.patch_size
        if h_img % ps != 0 or w_img % ps != 0:
            raise ValueError(
                f"Image dimensions ({h_img}, {w_img}) must be divisible by patch_size={ps}"
            )

        x = self.patch_embed(pixel_values)
        grid_h, grid_w = x.shape[2], x.shape[3]
        x = x.flatten(2).transpose(1, 2).contiguous()
        x = self.patch_norm(x)

        rope_2d = self.rope_2d(grid_h, grid_w, device=x.device)
        hidden_states: list[torch.Tensor] | None = [] if return_hidden_states else None

        for layer in self.layers:
            x = layer(x, rope_2d=rope_2d)
            if hidden_states is not None:
                hidden_states.append(x)

        patch_tokens = self.final_norm(x)
        pooled = self.pooler(patch_tokens) if self.pooler is not None else patch_tokens.mean(dim=1)
        proj = self.head_proj(pooled)
        if normalize:
            proj = F.normalize(proj.float(), p=2, dim=-1).to(proj.dtype)

        return proj, patch_tokens, (grid_h, grid_w), hidden_states

    def get_vlm_features(
        self,
        pixel_values: torch.Tensor,
        layer_idx: int | None = None,
        pixel_shuffle: int | None = None,
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        """Extract spatial visual tokens ready for a Phase-2 VLM projector."""
        idx = int(self.vcfg.get("vlm_feature_layer", -2)) if layer_idx is None else int(layer_idx)
        need_hs = idx != -1
        _, patch_tokens, (gh, gw), hidden_states = self.forward(
            pixel_values, return_hidden_states=need_hs, normalize=False
        )
        if need_hs and hidden_states is not None:
            feats = self.final_norm(hidden_states[idx])
        else:
            feats = patch_tokens

        ps = int(self.vcfg.get("vlm_pixel_shuffle", 2)) if pixel_shuffle is None else int(pixel_shuffle)
        if ps > 1:
            if gh % ps != 0 or gw % ps != 0:
                raise ValueError(f"Grid ({gh}, {gw}) is not divisible by pixel_shuffle={ps}")
            bsz, _, dim = feats.shape
            feats = feats.view(bsz, gh, gw, dim)
            feats = feats.view(bsz, gh // ps, ps, gw // ps, ps, dim)
            feats = feats.permute(0, 1, 3, 2, 4, 5).contiguous()
            feats = feats.view(bsz, (gh // ps) * (gw // ps), dim * ps * ps)
            gh, gw = gh // ps, gw // ps
        return feats, (gh, gw)


class DeepKediTextEncoder(nn.Module):
    """Bidirectional text encoder with 1D-RoPE, QK-Norm, SwiGLU, and MAP pooling."""

    def __init__(self, tcfg: dict[str, Any], embed_dim: int) -> None:
        super().__init__()
        self.tcfg = dict(tcfg)
        self.embed_dim = int(embed_dim)
        vocab_size = int(tcfg["vocab_size"])
        d_model = int(tcfg["d_model"])
        token_embed_dim = tcfg.get("token_embed_dim")
        n_layers = int(tcfg["n_layers"])
        n_heads = int(tcfg["n_heads"])
        head_dim = int(tcfg["head_dim"])
        intermediate_size = int(tcfg["intermediate_size"])
        max_seq_len = int(tcfg.get("max_seq_len", 128))
        qk_norm = bool(tcfg.get("qk_norm", True))
        rms_norm_eps = float(tcfg.get("rms_norm_eps", 1e-6))
        dropout = float(tcfg.get("dropout", 0.0))
        self.pad_token_id = int(tcfg.get("pad_token_id", 0))

        if token_embed_dim is not None and int(token_embed_dim) != d_model:
            self.embed_tokens = nn.Embedding(vocab_size, int(token_embed_dim), padding_idx=self.pad_token_id)
            self.embed_proj: nn.Module = nn.Linear(int(token_embed_dim), d_model, bias=False)
        else:
            self.embed_tokens = nn.Embedding(vocab_size, d_model, padding_idx=self.pad_token_id)
            self.embed_proj = nn.Identity()

        self.embed_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.rope_1d = RotaryEmbedding(
            head_dim, max_seq_len=max_seq_len, base=float(tcfg.get("rope_theta", 10000.0))
        )

        self.layers = nn.ModuleList(
            [
                EncoderBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    head_dim=head_dim,
                    intermediate_size=intermediate_size,
                    qk_norm=qk_norm,
                    rms_norm_eps=rms_norm_eps,
                    dropout=dropout,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model, eps=rms_norm_eps)

        if tcfg.get("pooling", "map") == "map":
            self.pooler: nn.Module | None = MultiheadAttentionPooler(
                d_model=d_model,
                n_heads=n_heads,
                head_dim=head_dim,
                intermediate_size=intermediate_size,
                qk_norm=qk_norm,
                rms_norm_eps=rms_norm_eps,
            )
        else:
            self.pooler = None

        self.head_proj = nn.Linear(d_model, self.embed_dim, bias=False)

    def _build_sdpa_mask(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        if attention_mask is None:
            valid = input_ids != self.pad_token_id
        else:
            valid = attention_mask.to(torch.bool)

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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, seq_len = input_ids.shape
        sdpa_mask, valid_mask = self._build_sdpa_mask(input_ids, attention_mask)

        x = self.embed_drop(self.embed_proj(self.embed_tokens(input_ids)))
        rope_1d = self.rope_1d(seq_len, offset=0, device=x.device)

        for layer in self.layers:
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
        return proj, token_features


def _load_image_rgb_array(image_or_path: Any) -> np.ndarray:
    if isinstance(image_or_path, (str, Path)):
        if PILImage is None:
            raise ImportError("Pillow (PIL) is required to load image files from disk.")
        with PILImage.open(image_or_path) as im:
            return np.array(im.convert("RGB"), dtype=np.uint8, copy=True)
    if PILImage is not None and isinstance(image_or_path, PILImage.Image):
        return np.array(image_or_path.convert("RGB"), dtype=np.uint8, copy=True)
    if isinstance(image_or_path, torch.Tensor):
        arr = image_or_path.detach().cpu().numpy()
        if arr.ndim == 3 and arr.shape[0] in {1, 3} and arr.shape[2] not in {1, 3}:
            arr = np.transpose(arr, (1, 2, 0))
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255.0 if arr.max() <= 1.0 + 1e-3 and arr.min() >= 0.0 else arr, 0, 255).astype(np.uint8)
        if arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        return arr
    if isinstance(image_or_path, np.ndarray):
        arr = image_or_path
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        elif arr.ndim == 3 and arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255.0 if arr.max() <= 1.0 + 1e-3 and arr.min() >= 0.0 else arr, 0, 255).astype(np.uint8)
        return arr
    raise TypeError(f"Unsupported image input type: {type(image_or_path)!r}")


@dataclass
class DeepKediEmbedOutput(ModelOutput):
    """Output type for :class:`DeepKediEmbedModel`."""

    image_embeds: torch.Tensor | None = None
    text_embeds: torch.Tensor | None = None
    logits_per_image: torch.Tensor | None = None
    logits_per_text: torch.Tensor | None = None
    patch_tokens: torch.Tensor | None = None
    grid_size: tuple[int, int] | None = None


class DeepKediEmbedModel(PreTrainedModel):
    """Hugging Face ``AutoModel`` implementation of DeepKedi Image/Text Dual-Encoder."""

    config_class = DeepKediEmbedConfig
    supports_gradient_checkpointing = False

    def __init__(self, config: DeepKediEmbedConfig) -> None:
        super().__init__(config)
        self.vision = DeepKediVisionEncoder(config.vision_config, embed_dim=config.embed_dim)
        self.text = DeepKediTextEncoder(config.text_config, embed_dim=config.embed_dim)
        self.logit_scale = nn.Parameter(torch.tensor(float(config.init_logit_scale), dtype=torch.float32))
        self.logit_bias = nn.Parameter(torch.tensor(float(config.init_logit_bias), dtype=torch.float32))
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        std = float(getattr(self.config, "init_std", 0.02))
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()
        elif isinstance(module, nn.Conv2d):
            fan_in = module.in_channels * module.kernel_size[0] * module.kernel_size[1]
            nn.init.normal_(module.weight, mean=0.0, std=1.0 / math.sqrt(fan_in))
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    @staticmethod
    def _maybe_truncate(emb: torch.Tensor, truncate_dim: int | None, normalize: bool) -> torch.Tensor:
        if truncate_dim is not None and truncate_dim < emb.size(-1):
            emb = emb[:, :truncate_dim]
            if normalize:
                emb = F.normalize(emb.float(), p=2, dim=-1).to(emb.dtype)
        return emb

    def preprocess_images(
        self,
        images: Sequence[Any],
        image_size: int | None = None,
    ) -> torch.Tensor:
        """Pure-PyTorch center-crop + bilinear(antialias) + normalize matching training eval."""
        size = int(image_size or self.config.vision_config.get("image_size", 256))
        mean = torch.tensor(self.config.image_mean, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(self.config.image_std, dtype=torch.float32).view(3, 1, 1)

        tensors: list[torch.Tensor] = []
        for im in images:
            rgb = _load_image_rgb_array(im)
            t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0
            _, h, w = t.shape
            side = min(h, w)
            top = (h - side) // 2
            left = (w - side) // 2
            t = t[:, top : top + side, left : left + side]
            if t.shape[1] != size or t.shape[2] != size:
                t = F.interpolate(
                    t.unsqueeze(0),
                    size=(size, size),
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                ).squeeze(0)
            tensors.append((t - mean) / std)
        return torch.stack(tensors, dim=0)

    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        truncate_dim: int | None = None,
        normalize: bool = True,
    ) -> torch.Tensor:
        """Encode ``[B, 3, H, W]`` pixel tensors into L2-normalized embeddings ``[B, D]``."""
        emb, _, _, _ = self.vision(pixel_values, return_hidden_states=False, normalize=normalize)
        return self._maybe_truncate(emb, truncate_dim=truncate_dim, normalize=normalize)

    def get_text_features(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        truncate_dim: int | None = None,
        normalize: bool = True,
    ) -> torch.Tensor:
        """Encode token IDs ``[B, T]`` into L2-normalized embeddings ``[B, D]``."""
        emb, _ = self.text(input_ids, attention_mask=attention_mask, normalize=normalize)
        return self._maybe_truncate(emb, truncate_dim=truncate_dim, normalize=normalize)

    def get_vlm_features(
        self,
        pixel_values: torch.Tensor,
        layer_idx: int | None = None,
        pixel_shuffle: int | None = None,
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        """Extract spatial visual tokens ``[B, N_vlm, D_vlm]`` for a Phase-2 VLM projector."""
        return self.vision.get_vlm_features(
            pixel_values, layer_idx=layer_idx, pixel_shuffle=pixel_shuffle
        )

    @torch.no_grad()
    def encode_images(
        self,
        images: Sequence[Any],
        batch_size: int = 32,
        truncate_dim: int | None = None,
        normalize: bool = True,
        image_size: int | None = None,
    ) -> torch.Tensor:
        """End-to-end helper accepting PIL images, file paths, or RGB numpy arrays."""
        dev = next(self.parameters()).device
        dt = next(self.parameters()).dtype
        chunks: list[torch.Tensor] = []
        for start in range(0, len(images), batch_size):
            pv = self.preprocess_images(images[start : start + batch_size], image_size=image_size)
            pv = pv.to(device=dev, dtype=dt)
            chunks.append(self.get_image_features(pv, truncate_dim=truncate_dim, normalize=normalize).float().cpu())
        return torch.cat(chunks, dim=0)

    def forward(
        self,
        pixel_values: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        truncate_dim: int | None = None,
        return_dict: bool | None = None,
        **kwargs: Any,
    ) -> DeepKediEmbedOutput | tuple[Any, ...]:
        return_dict = True if return_dict is None else return_dict

        image_embeds: torch.Tensor | None = None
        patch_tokens: torch.Tensor | None = None
        grid_size: tuple[int, int] | None = None
        if pixel_values is not None:
            image_embeds, patch_tokens, grid_size, _ = self.vision(
                pixel_values, return_hidden_states=False, normalize=True
            )
            image_embeds = self._maybe_truncate(image_embeds, truncate_dim=truncate_dim, normalize=True)

        text_embeds: torch.Tensor | None = None
        if input_ids is not None:
            text_embeds, _ = self.text(input_ids, attention_mask=attention_mask, normalize=True)
            text_embeds = self._maybe_truncate(text_embeds, truncate_dim=truncate_dim, normalize=True)

        logits_per_image: torch.Tensor | None = None
        logits_per_text: torch.Tensor | None = None
        if image_embeds is not None and text_embeds is not None:
            scale = self.logit_scale.float().clamp(max=self.config.max_logit_scale).exp()
            logits_per_image = (image_embeds.float() @ text_embeds.float().T) * scale + self.logit_bias.float()
            logits_per_text = logits_per_image.T

        if not return_dict:
            return (image_embeds, text_embeds, logits_per_image, logits_per_text, patch_tokens, grid_size)

        return DeepKediEmbedOutput(
            image_embeds=image_embeds,
            text_embeds=text_embeds,
            logits_per_image=logits_per_image,
            logits_per_text=logits_per_text,
            patch_tokens=patch_tokens,
            grid_size=grid_size,
        )
