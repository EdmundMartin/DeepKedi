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


class RotaryEmbedding(nn.Module):
    """Precomputed Rotary Positional Embeddings (RoPE) with dynamic sequence extension."""

    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0) -> None:
        super().__init__()
        assert dim % 2 == 0, f"RoPE dim must be even, got {dim}"
        self.dim = dim
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._max_cached = 0
        self.register_buffer("cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False)
        self._build_cache(max_seq_len, device=inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat([freqs, freqs], dim=-1)
        self.cos_cached = emb.cos()
        self.sin_cached = emb.sin()
        self._max_cached = seq_len

    def forward(
        self, seq_len: int, offset: int = 0, device: torch.device | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        needed = seq_len + offset
        dev = device or self.inv_freq.device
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
    cos = cos.unsqueeze(0).unsqueeze(0).to(torch.float32)
    sin = sin.unsqueeze(0).unsqueeze(0).to(torch.float32)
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
