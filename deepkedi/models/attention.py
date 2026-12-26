"""Attention mechanisms for the DeepKedi Architecture Zoo.

Implements three distinct, composable attention paradigms (all pure PyTorch + SDPA
so they run natively and fast on AMD ROCm RDNA 3.5 as well as CUDA/CPU):
  1. ``GQAAttention``: Grouped-Query Attention with RoPE, QK-Norm, optional sliding window.
  2. ``MLAAttention``: DeepSeek-V2/V3 style Multi-Head Latent Attention (low-rank KV
     compression + decoupled RoPE keys for massive KV-cache reduction).
  3. ``GatedLinearAttention``: Chunkwise-parallel Gated Linear Attention (GLA) with
     short causal depthwise convolution and data-dependent exponential decay gates.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from deepkedi.config import AttentionConfig
from deepkedi.models.layers import RMSNorm, RotaryEmbedding, apply_rope


class GQAAttention(nn.Module):
    """Modern Grouped-Query Attention with RoPE, QK-Norm, and optional sliding window."""

    def __init__(
        self,
        d_model: int,
        attn_cfg: AttentionConfig,
        max_seq_len: int = 2048,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = attn_cfg.n_heads
        self.n_kv_heads = attn_cfg.n_kv_heads
        self.head_dim = attn_cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        assert self.n_heads % self.n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"

        self.sliding_window = attn_cfg.sliding_window
        self.attn_dropout = attn_cfg.attn_dropout

        self.q_proj = nn.Linear(d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, d_model, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps) if attn_cfg.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps) if attn_cfg.qk_norm else nn.Identity()
        self.rope: RotaryEmbedding
        self.softmax_scale: float | None = None
        self.configure_rope(attn_cfg, max_seq_len=max_seq_len)

    def configure_rope(self, attn_cfg: AttentionConfig, max_seq_len: int) -> None:
        """Build or rebuild RotaryEmbedding & YaRN softmax scale (preserves all model weights)."""
        dev = self.q_proj.weight.device
        self.rope = RotaryEmbedding(
            self.head_dim,
            max_seq_len=max_seq_len,
            base=attn_cfg.rope_theta,
            scaling_type=attn_cfg.rope_scaling_type,
            scaling_factor=attn_cfg.rope_scaling_factor,
            original_max_seq_len=attn_cfg.rope_original_max_seq_len or max_seq_len,
            beta_fast=attn_cfg.yarn_beta_fast,
            beta_slow=attn_cfg.yarn_beta_slow,
            mscale=attn_cfg.yarn_mscale,
            mscale_all_dim=attn_cfg.yarn_mscale_all_dim,
        ).to(dev)
        if self.rope.attn_softmax_mul != 1.0:
            self.softmax_scale = (self.head_dim ** -0.5) * self.rope.attn_softmax_mul
        else:
            self.softmax_scale = None

    def forward(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        past_len = past_kv[0].shape[2] if past_kv is not None else 0
        cos, sin = self.rope(seq_len, offset=past_len, device=x.device, position_ids=position_ids)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)

        present_kv = (k, v) if use_cache else None

        # Expand KV heads for GQA
        if self.n_rep > 1:
            k_exp = k.repeat_interleave(self.n_rep, dim=1)
            v_exp = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_exp, v_exp = k, v

        total_kv = k_exp.shape[2]
        drop_p = self.attn_dropout if self.training else 0.0
        has_pad = attention_mask is not None and not bool(attention_mask.all())

        if has_pad:
            key_keep = attention_mask[:, -total_kv:].bool().unsqueeze(1).unsqueeze(2)
            if seq_len == 1 and past_len > 0:
                mask = key_keep
            else:
                q_pos = torch.arange(past_len, past_len + seq_len, device=x.device)
                k_pos = torch.arange(0, total_kv, device=x.device)
                causal = (k_pos[None, :] <= q_pos[:, None]).unsqueeze(0).unsqueeze(0)
                mask = causal & key_keep
            all_false = ~mask.any(dim=-1, keepdim=True)
            mask = mask | all_false
            out = F.scaled_dot_product_attention(
                q, k_exp, v_exp, attn_mask=mask, dropout_p=drop_p, scale=self.softmax_scale
            )
        elif self.sliding_window is not None and total_kv > self.sliding_window:
            q_pos = torch.arange(past_len, past_len + seq_len, device=x.device)
            k_pos = torch.arange(0, total_kv, device=x.device)
            diff = q_pos[:, None] - k_pos[None, :]
            mask = (diff >= 0) & (diff < self.sliding_window)
            out = F.scaled_dot_product_attention(
                q, k_exp, v_exp, attn_mask=mask, dropout_p=drop_p, scale=self.softmax_scale
            )
        elif past_len == 0:
            out = F.scaled_dot_product_attention(
                q, k_exp, v_exp, is_causal=True, dropout_p=drop_p, scale=self.softmax_scale
            )
        elif seq_len == 1:
            # Single-token decode attends to all cached tokens causally
            out = F.scaled_dot_product_attention(
                q, k_exp, v_exp, is_causal=False, dropout_p=drop_p, scale=self.softmax_scale
            )
        else:
            q_pos = torch.arange(past_len, past_len + seq_len, device=x.device)
            k_pos = torch.arange(0, total_kv, device=x.device)
            mask = k_pos[None, :] <= q_pos[:, None]
            out = F.scaled_dot_product_attention(
                q, k_exp, v_exp, attn_mask=mask, dropout_p=drop_p, scale=self.softmax_scale
            )

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.o_proj(out), present_kv


class MLAAttention(nn.Module):
    """DeepSeek-V2/V3 style Multi-Head Latent Attention (MLA).

    Compresses KV representations into a compact low-rank latent vector ``c_kv``
    (dimension ``kv_lora_rank``) plus a single shared decoupled RoPE key ``k_rope``
    (dimension ``rope_head_dim``). Only ``(c_kv, k_rope)`` is cached during inference,
    reducing KV-cache footprint by 4x-8x while preserving multi-head expressivity.
    """

    def __init__(
        self,
        d_model: int,
        attn_cfg: AttentionConfig,
        max_seq_len: int = 2048,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = attn_cfg.n_heads
        self.kv_lora_rank = attn_cfg.kv_lora_rank
        self.q_lora_rank = attn_cfg.q_lora_rank
        self.rope_head_dim = attn_cfg.rope_head_dim
        self.nope_head_dim = max(attn_cfg.head_dim - attn_cfg.rope_head_dim, 16)
        self.qk_head_dim = self.nope_head_dim + self.rope_head_dim
        self.v_head_dim = attn_cfg.v_head_dim
        self.attn_dropout = attn_cfg.attn_dropout

        # Query path (optional low-rank Q compression)
        if self.q_lora_rank > 0:
            self.q_down = nn.Linear(d_model, self.q_lora_rank, bias=False)
            self.q_norm = RMSNorm(self.q_lora_rank, eps=rms_norm_eps)
            self.q_up = nn.Linear(self.q_lora_rank, self.n_heads * self.qk_head_dim, bias=False)
        else:
            self.q_down = None
            self.q_norm = None
            self.q_proj = nn.Linear(d_model, self.n_heads * self.qk_head_dim, bias=False)

        # Low-rank KV compression + decoupled RoPE key
        self.kv_down_with_rope = nn.Linear(
            d_model, self.kv_lora_rank + self.rope_head_dim, bias=False
        )
        self.kv_norm = RMSNorm(self.kv_lora_rank, eps=rms_norm_eps)
        self.kv_up = nn.Linear(
            self.kv_lora_rank,
            self.n_heads * (self.nope_head_dim + self.v_head_dim),
            bias=False,
        )

        self.o_proj = nn.Linear(self.n_heads * self.v_head_dim, d_model, bias=False)
        self.rope: RotaryEmbedding
        self.softmax_scale: float | None = None
        self.configure_rope(attn_cfg, max_seq_len=max_seq_len)

    def configure_rope(self, attn_cfg: AttentionConfig, max_seq_len: int) -> None:
        """Build or rebuild decoupled MLA RotaryEmbedding & YaRN softmax scale."""
        dev = self.kv_down_with_rope.weight.device
        self.rope = RotaryEmbedding(
            self.rope_head_dim,
            max_seq_len=max_seq_len,
            base=attn_cfg.rope_theta,
            scaling_type=attn_cfg.rope_scaling_type,
            scaling_factor=attn_cfg.rope_scaling_factor,
            original_max_seq_len=attn_cfg.rope_original_max_seq_len or max_seq_len,
            beta_fast=attn_cfg.yarn_beta_fast,
            beta_slow=attn_cfg.yarn_beta_slow,
            mscale=attn_cfg.yarn_mscale,
            mscale_all_dim=attn_cfg.yarn_mscale_all_dim,
        ).to(dev)
        if self.rope.attn_softmax_mul != 1.0:
            self.softmax_scale = (self.qk_head_dim ** -0.5) * self.rope.attn_softmax_mul
        else:
            self.softmax_scale = None

    def forward(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        bsz, seq_len, _ = x.shape

        # Queries
        if self.q_down is not None:
            q = self.q_up(self.q_norm(self.q_down(x)))
        else:
            q = self.q_proj(x)
        q = q.view(bsz, seq_len, self.n_heads, self.qk_head_dim).transpose(1, 2)
        q_nope, q_rope = torch.split(q, [self.nope_head_dim, self.rope_head_dim], dim=-1)

        # Compressed KV latent + shared RoPE key
        kv_compressed = self.kv_down_with_rope(x)
        c_kv, k_rope = torch.split(kv_compressed, [self.kv_lora_rank, self.rope_head_dim], dim=-1)
        c_kv = self.kv_norm(c_kv)  # [B, T, kv_lora_rank]
        k_rope = k_rope.unsqueeze(1)  # [B, 1, T, rope_head_dim]

        past_len = past_kv[0].shape[1] if past_kv is not None else 0
        cos, sin = self.rope(seq_len, offset=past_len, device=x.device, position_ids=position_ids)
        q_rope = apply_rope(q_rope, cos, sin)
        k_rope = apply_rope(k_rope, cos, sin)

        if past_kv is not None:
            c_kv = torch.cat([past_kv[0], c_kv], dim=1)
            k_rope = torch.cat([past_kv[1], k_rope], dim=2)

        present_kv = (c_kv, k_rope) if use_cache else None

        total_kv = c_kv.shape[1]
        kv_up = self.kv_up(c_kv).view(bsz, total_kv, self.n_heads, self.nope_head_dim + self.v_head_dim)
        kv_up = kv_up.transpose(1, 2)  # [B, H, T_kv, nope + v]
        k_nope, v = torch.split(kv_up, [self.nope_head_dim, self.v_head_dim], dim=-1)

        # Broadcast shared decoupled RoPE key across heads
        k_rope_exp = k_rope.expand(bsz, self.n_heads, total_kv, self.rope_head_dim)
        q_full = torch.cat([q_nope, q_rope], dim=-1)
        k_full = torch.cat([k_nope, k_rope_exp], dim=-1)

        drop_p = self.attn_dropout if self.training else 0.0
        has_pad = attention_mask is not None and not bool(attention_mask.all())
        if has_pad:
            key_keep = attention_mask[:, -total_kv:].bool().unsqueeze(1).unsqueeze(2)
            if seq_len == 1 and past_len > 0:
                mask = key_keep
            else:
                q_pos = torch.arange(past_len, past_len + seq_len, device=x.device)
                k_pos = torch.arange(0, total_kv, device=x.device)
                causal = (k_pos[None, :] <= q_pos[:, None]).unsqueeze(0).unsqueeze(0)
                mask = causal & key_keep
            all_false = ~mask.any(dim=-1, keepdim=True)
            mask = mask | all_false
            out = F.scaled_dot_product_attention(
                q_full, k_full, v, attn_mask=mask, dropout_p=drop_p, scale=self.softmax_scale
            )
        elif past_len == 0:
            out = F.scaled_dot_product_attention(
                q_full, k_full, v, is_causal=True, dropout_p=drop_p, scale=self.softmax_scale
            )
        elif seq_len == 1:
            out = F.scaled_dot_product_attention(
                q_full, k_full, v, is_causal=False, dropout_p=drop_p, scale=self.softmax_scale
            )
        else:
            q_pos = torch.arange(past_len, past_len + seq_len, device=x.device)
            k_pos = torch.arange(0, total_kv, device=x.device)
            mask = k_pos[None, :] <= q_pos[:, None]
            out = F.scaled_dot_product_attention(
                q_full, k_full, v, attn_mask=mask, dropout_p=drop_p, scale=self.softmax_scale
            )

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.v_head_dim)
        return self.o_proj(out), present_kv


class GatedLinearAttention(nn.Module):
    """Chunkwise-parallel Gated Linear Attention (GLA) with short causal Conv1D.

    Inspired by GLA (Yang et al., 2024) and Qwen3-Next linear attention blocks:
      - Short causal depthwise conv1d (kernel=4) on Q/K/V for crisp local context.
      - Per-head, per-dim data-dependent log-decay gate ``log_alpha_t in (-inf, 0)``.
      - Exact chunkwise parallel matmul within chunks + recurrent matrix state across
        chunks — runs natively on ROCm without custom CUDA kernels!
      - Constant-memory O(1)-per-token state cache ``(S, conv_state)`` during generation.
    """

    def __init__(
        self,
        d_model: int,
        attn_cfg: AttentionConfig,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = attn_cfg.n_heads
        self.chunk_size = attn_cfg.gla_chunk_size
        self.key_dim = max(int(d_model * attn_cfg.gla_expand_k) // self.n_heads, 16)
        self.val_dim = max(int(d_model * attn_cfg.gla_expand_v) // self.n_heads, 16)
        self.total_k = self.n_heads * self.key_dim
        self.total_v = self.n_heads * self.val_dim

        self.q_proj = nn.Linear(d_model, self.total_k, bias=False)
        self.k_proj = nn.Linear(d_model, self.total_k, bias=False)
        self.v_proj = nn.Linear(d_model, self.total_v, bias=False)
        # Per-head scalar log-decay gate (fast & numerically crisp in chunked form)
        self.decay_proj = nn.Linear(d_model, self.n_heads, bias=True)
        # Initialize bias positively so initial memory retention is ~0.95 (log-decay ~ -0.05)
        nn.init.constant_(self.decay_proj.bias, 3.0)
        # Output gate
        self.g_proj = nn.Linear(d_model, self.total_v, bias=False)
        self.o_proj = nn.Linear(self.total_v, d_model, bias=False)

        # Short causal depthwise conv1d over Q, K, V
        self.conv_kernel = 4
        conv_dim = 2 * self.total_k + self.total_v
        self.short_conv = nn.Conv1d(
            conv_dim, conv_dim, kernel_size=self.conv_kernel, groups=conv_dim, bias=True
        )
        self.out_norm = RMSNorm(self.val_dim, eps=rms_norm_eps)
        self.q_norm = RMSNorm(self.key_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(self.key_dim, eps=rms_norm_eps)

    def _apply_short_conv(
        self, qkv: torch.Tensor, conv_state: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # qkv: [B, T, C] -> [B, C, T]
        x = qkv.transpose(1, 2)
        pad_len = self.conv_kernel - 1
        if conv_state is None:
            x_padded = F.pad(x, (pad_len, 0))
        else:
            x_padded = torch.cat([conv_state, x], dim=-1)
        new_conv_state = x_padded[:, :, -pad_len:].detach()
        y = self.short_conv(x_padded)
        return F.silu(y).transpose(1, 2), new_conv_state

    def forward(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        bsz, seq_len, _ = x.shape
        orig_dtype = x.dtype

        prev_state = past_kv[0] if past_kv is not None else None
        prev_conv = past_kv[1] if past_kv is not None else None

        qkv_raw = torch.cat([self.q_proj(x), self.k_proj(x), self.v_proj(x)], dim=-1)
        qkv, new_conv = self._apply_short_conv(qkv_raw, prev_conv)
        q, k, v = torch.split(qkv, [self.total_k, self.total_k, self.total_v], dim=-1)

        q = self.q_norm(q.view(bsz, seq_len, self.n_heads, self.key_dim)).transpose(1, 2)  # [B, H, T, K]
        k = self.k_norm(k.view(bsz, seq_len, self.n_heads, self.key_dim)).transpose(1, 2)  # [B, H, T, K]
        v = v.view(bsz, seq_len, self.n_heads, self.val_dim).transpose(1, 2)  # [B, H, T, V]

        # Scale queries for stable dot-product magnitude
        q = q * (self.key_dim ** -0.5)

        # Log-decay in (-inf, 0), computed in fp32 for exact cumsum stability
        log_alpha = F.logsigmoid(self.decay_proj(x).float()).transpose(1, 2)  # [B, H, T]
        # Clamp floor so exp(cumsum) never underflows to NaN
        log_alpha = log_alpha.clamp(min=-5.0)

        # Recurrent state S: [B, H, K, V] in fp32
        state = (
            prev_state.float()
            if prev_state is not None
            else torch.zeros(bsz, self.n_heads, self.key_dim, self.val_dim, device=x.device, dtype=torch.float32)
        )

        qf, kf, vf = q.float(), k.float(), v.float()

        if seq_len == 1:
            # Fast O(1) single-step decode
            alpha = log_alpha[:, :, 0].exp().unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]
            kv_outer = torch.einsum("bhk,bhv->bhkv", kf[:, :, 0], vf[:, :, 0])
            state = alpha * state + kv_outer
            out = torch.einsum("bhk,bhkv->bhv", qf[:, :, 0], state).unsqueeze(2)
        else:
            # Chunkwise parallel training / prefill
            c = min(self.chunk_size, seq_len)
            pad_t = (c - (seq_len % c)) % c
            if pad_t > 0:
                qf = F.pad(qf, (0, 0, 0, pad_t))
                kf = F.pad(kf, (0, 0, 0, pad_t))
                vf = F.pad(vf, (0, 0, 0, pad_t))
                log_alpha = F.pad(log_alpha, (0, pad_t))

            n_chunks = qf.shape[2] // c
            qc = qf.view(bsz, self.n_heads, n_chunks, c, self.key_dim)
            kc = kf.view(bsz, self.n_heads, n_chunks, c, self.key_dim)
            vc = vf.view(bsz, self.n_heads, n_chunks, c, self.val_dim)
            la = log_alpha.view(bsz, self.n_heads, n_chunks, c)

            # Cumulative log-decay inside each chunk: g[..., i] = sum_{m=0..i} log_alpha[m]
            g = torch.cumsum(la, dim=-1)  # [B, H, N, C]
            # Intra-chunk causal decay matrix: D[i, j] = exp(g[i] - g[j]) for i >= j else 0
            causal_mask = torch.tril(torch.ones(c, c, device=x.device, dtype=torch.bool))
            diff = g.unsqueeze(-1) - g.unsqueeze(-2)  # [B, H, N, C, C]
            diff = diff.masked_fill(~causal_mask, -1e9)
            decay_mat = torch.exp(diff.clamp(max=0.0)) * causal_mask

            # Intra-chunk attention: (Q K^T * decay_mat) V
            qk = torch.einsum("bhnik,bhnjk->bhnij", qc, kc) * decay_mat
            intra_out = torch.einsum("bhnij,bhnjv->bhniv", qk, vc)

            # Inter-chunk recurrence across N chunks (typically 4-16 chunks -> super fast!)
            chunk_outs = []
            for idx in range(n_chunks):
                g_i = g[:, :, idx]  # [B, H, C]
                # Contribution from prior state S: (q_i * exp(g_i)) @ S
                q_scaled = qc[:, :, idx] * torch.exp(g_i).unsqueeze(-1)
                inter_i = torch.einsum("bhck,bhkv->bhcv", q_scaled, state)
                chunk_outs.append(intra_out[:, :, idx] + inter_i)

                # Update state for next chunk:
                # S_new = exp(g_last) * S + sum_j exp(g_last - g_j) * k_j^T v_j
                g_last = g_i[:, :, -1:]  # [B, H, 1]
                k_decay = torch.exp((g_last - g_i).clamp(max=0.0)).unsqueeze(-1)
                k_weighted = kc[:, :, idx] * k_decay
                kv_chunk = torch.einsum("bhck,bhcv->bhkv", k_weighted, vc[:, :, idx])
                state = torch.exp(g_last).unsqueeze(-1) * state + kv_chunk

            out = torch.cat(chunk_outs, dim=2)  # [B, H, T_pad, V]
            if pad_t > 0:
                out = out[:, :, :seq_len, :]

        # Normalize per head, apply SiLU output gate, project back to d_model
        out = self.out_norm(out.to(orig_dtype)).transpose(1, 2).contiguous().view(bsz, seq_len, self.total_v)
        gate = F.silu(self.g_proj(x))
        out = self.o_proj(out * gate)

        present_kv = (state.detach(), new_conv) if use_cache else None
        return out, present_kv


def build_attention(
    d_model: int,
    attn_cfg: AttentionConfig,
    layer_idx: int,
    max_seq_len: int = 2048,
    rms_norm_eps: float = 1e-6,
) -> nn.Module:
    """Factory that constructs the configured attention module for a given layer index."""
    if attn_cfg.attn_type == "gqa":
        return GQAAttention(d_model, attn_cfg, max_seq_len=max_seq_len, rms_norm_eps=rms_norm_eps)
    if attn_cfg.attn_type == "mla":
        return MLAAttention(d_model, attn_cfg, max_seq_len=max_seq_len, rms_norm_eps=rms_norm_eps)
    if attn_cfg.attn_type == "gla":
        return GatedLinearAttention(d_model, attn_cfg, rms_norm_eps=rms_norm_eps)
    if attn_cfg.attn_type == "hybrid_gla_gqa":
        # Every `full_attn_every`-th layer (1-indexed) uses full GQA; others use GLA
        if (layer_idx + 1) % max(attn_cfg.full_attn_every, 1) == 0:
            return GQAAttention(d_model, attn_cfg, max_seq_len=max_seq_len, rms_norm_eps=rms_norm_eps)
        return GatedLinearAttention(d_model, attn_cfg, rms_norm_eps=rms_norm_eps)
    raise ValueError(f"Unknown attn_type: {attn_cfg.attn_type!r}")
