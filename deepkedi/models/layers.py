"""Core neural network building blocks for DeepKedi (ROCm-friendly pure PyTorch)."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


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


class AdaRMSNorm(nn.Module):
    """Step-conditioned Adaptive RMSNorm for Looped / Recurrent Transformer cores.

    Given a conditioning vector ``cond`` (derived from loop iteration index ``k``),
    produces zero-initialized residual scale ``(1 + gamma)`` and shift ``beta`` so
    at initialization every loop step behaves identically to standard RMSNorm.
    """

    def __init__(self, dim: int, cond_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = RMSNorm(dim, eps=eps)
        self.proj = nn.Linear(cond_dim, 2 * dim, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm(x)
        if cond is None:
            return h
        scale_shift = self.proj(cond)
        gamma, beta = scale_shift.chunk(2, dim=-1)
        # Broadcast cond [D] or [B, D] over [B, T, D]
        while gamma.ndim < h.ndim:
            gamma = gamma.unsqueeze(-2)
            beta = beta.unsqueeze(-2)
        return h * (1.0 + gamma) + beta


def yarn_get_mscale(scale: float = 1.0, mscale: float = 1.0) -> float:
    """DeepSeek-V3 / Peng et al. (2023) YaRN attention temperature factor."""
    if scale <= 1.0 or mscale <= 0.0:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def _yarn_find_correction_dim(
    num_rotations: float, dim: int, base: float, max_position_embeddings: int
) -> float:
    return (dim * math.log(max_position_embeddings / (num_rotations * 2.0 * math.pi))) / (
        2.0 * math.log(base)
    )


def yarn_find_correction_range(
    beta_fast: float, beta_slow: float, dim: int, base: float, max_position_embeddings: int
) -> tuple[int, int]:
    """Return ``(low, high)`` frequency indices bounding the YaRN NTK-by-parts ramp."""
    low = math.floor(_yarn_find_correction_dim(beta_fast, dim, base, max_position_embeddings))
    high = math.ceil(_yarn_find_correction_dim(beta_slow, dim, base, max_position_embeddings))
    return max(low, 0), min(high, dim - 1)


class RotaryEmbedding(nn.Module):
    """Precomputed Rotary Positional Embeddings (RoPE) with YaRN / Linear / NTK context scaling.

    All buffers are non-persistent so existing checkpoints can switch ``scaling_type`` and
    ``scaling_factor`` (e.g. enabling YaRN to extend 2K -> 8K/32K) without modifying weights.
    """

    def __init__(
        self,
        dim: int,
        max_seq_len: int = 2048,
        base: float = 10000.0,
        scaling_type: str = "none",
        scaling_factor: float = 1.0,
        original_max_seq_len: int | None = None,
        beta_fast: float = 32.0,
        beta_slow: float = 1.0,
        mscale: float = 1.0,
        mscale_all_dim: float = 1.0,
    ) -> None:
        super().__init__()
        assert dim % 2 == 0, f"RoPE dim must be even, got {dim}"
        self.dim = dim
        self.base = base
        self.scaling_type = scaling_type
        self.scaling_factor = float(scaling_factor)
        self.original_max_seq_len = int(original_max_seq_len or max_seq_len)
        self.beta_fast = float(beta_fast)
        self.beta_slow = float(beta_slow)
        self.mscale_param = float(mscale)
        self.mscale_all_dim = float(mscale_all_dim)

        inv_freq, cos_sin_scale, attn_softmax_mul = self._compute_inv_freq()
        self.cos_sin_scale = cos_sin_scale
        self.attn_softmax_mul = attn_softmax_mul

        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._max_cached = 0
        self.register_buffer("cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False)
        self._build_cache(max_seq_len, device=inv_freq.device)

    def _compute_inv_freq(self) -> tuple[torch.Tensor, float, float]:
        """Compute inverse frequencies, rotary cos/sin mscale, and SDPA softmax multiplier."""
        half_idx = torch.arange(0, self.dim, 2, dtype=torch.float32)
        freq_extra = 1.0 / (self.base ** (half_idx / self.dim))
        s = self.scaling_factor

        if self.scaling_type == "none" or s <= 1.0:
            return freq_extra, 1.0, 1.0

        if self.scaling_type == "linear":
            return freq_extra / s, 1.0, 1.0

        if self.scaling_type == "ntk":
            ntk_base = self.base * (s ** (self.dim / max(self.dim - 2, 2)))
            inv_freq = 1.0 / (ntk_base ** (half_idx / self.dim))
            return inv_freq, 1.0, 1.0

        if self.scaling_type == "yarn":
            freq_inter = freq_extra / s
            low, high = yarn_find_correction_range(
                self.beta_fast, self.beta_slow, self.dim, self.base, self.original_max_seq_len
            )
            span = max(float(high - low), 1e-3)
            ramp = torch.clamp(
                (torch.arange(self.dim // 2, dtype=torch.float32) - low) / span, 0.0, 1.0
            )
            # ramp == 0 -> keep high-freq extrapolation; ramp == 1 -> low-freq interpolation
            inv_freq = freq_inter * ramp + freq_extra * (1.0 - ramp)

            if self.mscale_all_dim > 0.0:
                # DeepSeek-V3 style: apply mscale_all_dim^2 uniformly to full QK^T softmax scale
                # (covers both nope and rope parts in MLA), and ratio to cos/sin.
                m_all = yarn_get_mscale(s, self.mscale_all_dim)
                m_rot = yarn_get_mscale(s, self.mscale_param) / m_all
                return inv_freq, m_rot, m_all * m_all

            # Standard Peng et al. YaRN: apply mscale directly to cos/sin (scales Q_rope & K_rope)
            m_rot = yarn_get_mscale(s, self.mscale_param)
            return inv_freq, m_rot, 1.0

        raise ValueError(f"Unknown rope_scaling_type: {self.scaling_type!r}")

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat([freqs, freqs], dim=-1)
        self.cos_cached = emb.cos() * self.cos_sin_scale
        self.sin_cached = emb.sin() * self.cos_sin_scale
        self._max_cached = seq_len

    def forward(
        self,
        seq_len: int,
        offset: int = 0,
        device: torch.device | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev = device or self.inv_freq.device
        if position_ids is not None:
            needed = int(position_ids.max().item()) + 1 if position_ids.numel() > 0 else seq_len
            if needed > self._max_cached or self.cos_cached.device != dev:
                self._build_cache(max(needed, self._max_cached * 2, 256), device=dev)
            pos = position_ids.to(dev)
            return self.cos_cached[pos], self.sin_cached[pos]
        needed = seq_len + offset
        if needed > self._max_cached or self.cos_cached.device != dev:
            self._build_cache(max(needed, self._max_cached * 2, 256), device=dev)
        return (
            self.cos_cached[offset : offset + seq_len],
            self.sin_cached[offset : offset + seq_len],
        )


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply rotary embedding to tensor of shape ``[B, H, T, D]``."""
    orig_dtype = x.dtype
    if cos.ndim == 2:
        cos = cos.unsqueeze(0).unsqueeze(0).to(torch.float32)
        sin = sin.unsqueeze(0).unsqueeze(0).to(torch.float32)
    else:
        # [B, T, D] -> [B, 1, T, D]
        cos = cos.unsqueeze(1).to(torch.float32)
        sin = sin.unsqueeze(1).to(torch.float32)
    xf = x.float()
    half = xf.shape[-1] // 2
    x1, x2 = xf[..., :half], xf[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    out = xf * cos + rotated * sin
    return out.to(orig_dtype)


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


def init_linear_scaled(linear: nn.Linear, std: float, residual_scale: float = 1.0) -> None:
    """Initialize linear layer with optional depth-scaled residual std."""
    nn.init.normal_(linear.weight, mean=0.0, std=std / math.sqrt(max(residual_scale, 1.0)))
    if linear.bias is not None:
        nn.init.zeros_(linear.bias)
