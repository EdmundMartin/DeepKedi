"""Transformer blocks and Manifold-Constrained Hyper-Connections (mHC) for DeepKedi."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from deepkedi.config import ModelConfig
from deepkedi.models.attention import build_attention
from deepkedi.models.layers import AdaRMSNorm, RMSNorm, SwiGLU
from deepkedi.models.moe import DeepSeekMoE


def sinkhorn_knopp(logits: torch.Tensor, n_iters: int = 10) -> torch.Tensor:
    """Project an ``[M, M]`` matrix onto the Birkhoff polytope (doubly stochastic).

    Guarantees spectral norm <= 1 and preserves residual signal magnitude across
    arbitrarily deep or looped networks (DeepSeek mHC style).
    """
    m = torch.exp(logits.float() - logits.float().amax(dim=(-2, -1), keepdim=True))
    for _ in range(n_iters):
        m = m / (m.sum(dim=-1, keepdim=True) + 1e-8)
        m = m / (m.sum(dim=-2, keepdim=True) + 1e-8)
    return m


class TransformerBlock(nn.Module):
    """Unified pre-norm Transformer block supporting Dense/MoE, GQA/MLA/GLA, & AdaRMSNorm."""

    def __init__(
        self,
        cfg: ModelConfig,
        layer_idx: int,
        use_step_cond: bool = False,
        cond_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.use_step_cond = use_step_cond

        if use_step_cond and cond_dim is not None:
            self.attn_norm: nn.Module = AdaRMSNorm(cfg.d_model, cond_dim, eps=cfg.rms_norm_eps)
            self.ffn_norm: nn.Module = AdaRMSNorm(cfg.d_model, cond_dim, eps=cfg.rms_norm_eps)
        else:
            self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
            self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)

        self.attn = build_attention(
            d_model=cfg.d_model,
            attn_cfg=cfg.attention,
            layer_idx=layer_idx,
            max_seq_len=cfg.max_seq_len,
            rms_norm_eps=cfg.rms_norm_eps,
        )

        self.is_moe = (cfg.ffn_type == "moe") and (layer_idx >= cfg.moe.first_k_dense_replace)
        if self.is_moe:
            self.ffn: nn.Module = DeepSeekMoE(
                d_model=cfg.d_model,
                intermediate_size=cfg.intermediate_size,
                moe_cfg=cfg.moe,
                max_loop_steps=cfg.loop.max_step_embeddings,
                dropout=cfg.dropout,
            )
        else:
            self.ffn = SwiGLU(cfg.d_model, cfg.intermediate_size, dropout=cfg.dropout)

    def _norm(self, norm_mod: nn.Module, x: torch.Tensor, step_cond: torch.Tensor | None) -> torch.Tensor:
        if isinstance(norm_mod, AdaRMSNorm):
            return norm_mod(x, step_cond)
        return norm_mod(x)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Any = None,
        use_cache: bool = False,
        step_cond: torch.Tensor | None = None,
        loop_step: int | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, Any, torch.Tensor]:
        # Attention sub-layer
        attn_in = self._norm(self.attn_norm, x, step_cond)
        attn_out, present_kv = self.attn(
            attn_in,
            past_kv=past_kv,
            use_cache=use_cache,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        x = x + attn_out

        # FFN / MoE sub-layer
        ffn_in = self._norm(self.ffn_norm, x, step_cond)
        if self.is_moe:
            ffn_out, aux_loss = self.ffn(ffn_in, loop_step=loop_step)
        else:
            ffn_out = self.ffn(ffn_in)
            aux_loss = x.new_zeros((), dtype=torch.float32)
        x = x + ffn_out

        return x, present_kv, aux_loss


class MHCTransformerBlock(nn.Module):
    """Manifold-Constrained Hyper-Connection (mHC) Transformer block.

    Operates on an ``M``-stream residual tensor ``H`` of shape ``[B, T, M, D]``:
      1. Reads a single-stream input ``x_in = sum_m w_pre[m] * H[..., m, :]`` (convex weights).
      2. Runs the sub-layer (Attention or FFN) on ``x_in`` -> ``y``.
      3. Mixes residual streams via a doubly-stochastic Sinkhorn matrix ``H_res @ H`` and
         writes ``y`` back via non-negative weights ``w_post``.
    """

    def __init__(
        self,
        cfg: ModelConfig,
        layer_idx: int,
        use_step_cond: bool = False,
        cond_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.m = max(cfg.mhc_streams, 2)
        self.inner = TransformerBlock(cfg, layer_idx, use_step_cond=use_step_cond, cond_dim=cond_dim)

        # Initialize doubly-stochastic residual mixing near identity (diagonal dominant)
        eye_logits = torch.eye(self.m) * 4.0
        self.attn_res_logits = nn.Parameter(eye_logits.clone())
        self.ffn_res_logits = nn.Parameter(eye_logits.clone())

        # Convex read weights & bounded write weights
        self.attn_pre_logits = nn.Parameter(torch.zeros(self.m))
        self.attn_post_logits = nn.Parameter(torch.zeros(self.m))
        self.ffn_pre_logits = nn.Parameter(torch.zeros(self.m))
        self.ffn_post_logits = nn.Parameter(torch.zeros(self.m))

    def _mhc_sublayer(
        self,
        streams: torch.Tensor,
        res_logits: torch.Tensor,
        pre_logits: torch.Tensor,
        post_logits: torch.Tensor,
        fn,
    ) -> tuple[torch.Tensor, Any]:
        # streams: [B, T, M, D]
        orig_dtype = streams.dtype
        w_pre = F.softmax(pre_logits.float(), dim=0).to(orig_dtype)  # [M]
        w_post = (2.0 * torch.sigmoid(post_logits.float())).to(orig_dtype) / self.m  # [M]
        h_res = sinkhorn_knopp(res_logits).to(orig_dtype)  # [M, M]

        # Read single-stream input
        x_in = torch.einsum("m,btmd->btd", w_pre, streams)
        y, extra = fn(x_in)

        # Doubly-stochastic residual mix + writeback
        mixed = torch.einsum("ij,btjd->btid", h_res, streams)
        out_streams = mixed + torch.einsum("m,btd->btmd", w_post, y)
        return out_streams, extra

    def forward(
        self,
        streams: torch.Tensor,
        past_kv: Any = None,
        use_cache: bool = False,
        step_cond: torch.Tensor | None = None,
        loop_step: int | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, Any, torch.Tensor]:
        def _attn_fn(x_in: torch.Tensor):
            normed = self.inner._norm(self.inner.attn_norm, x_in, step_cond)
            return self.inner.attn(
                normed,
                past_kv=past_kv,
                use_cache=use_cache,
                attention_mask=attention_mask,
                position_ids=position_ids,
            )

        streams, present_kv = self._mhc_sublayer(
            streams,
            self.attn_res_logits,
            self.attn_pre_logits,
            self.attn_post_logits,
            _attn_fn,
        )

        def _ffn_fn(x_in: torch.Tensor):
            normed = self.inner._norm(self.inner.ffn_norm, x_in, step_cond)
            if self.inner.is_moe:
                return self.inner.ffn(normed, loop_step=loop_step)
            return self.inner.ffn(normed), x_in.new_zeros((), dtype=torch.float32)

        streams, aux_loss = self._mhc_sublayer(
            streams,
            self.ffn_res_logits,
            self.ffn_pre_logits,
            self.ffn_post_logits,
            _ffn_fn,
        )
        return streams, present_kv, aux_loss
