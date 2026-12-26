"""DeepSeek-V3 style Fine-Grained Mixture-of-Experts (MoE) with ZERO-graph-break batched bmm.

Features:
  - Always-active shared SwiGLU expert(s) to capture common knowledge.
  - Fine-grained routed SwiGLU experts stored as contiguous 3D tensors
    (``w_gate_up: [E, D, 2*H]``, ``w_down: [E, H, D]``) executed in ONE fused
    ``torch.bmm`` Tensor Core kernel per projection — ZERO Python loops, ZERO
    CPU-GPU syncs, ZERO ``torch.compile`` graph breaks!
  - Auxiliary-loss-free dynamic bias balancing (DeepSeek-V3 style) + optional router z-loss.
  - Optional loop-step-conditioned routing bias for Looped MoE.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from deepkedi.config import MoEConfig
from deepkedi.models.layers import SwiGLU


class DeepSeekMoE(nn.Module):
    """Fine-grained Sparse MoE layer with shared expert, aux-free balancing, and batched bmm."""

    def __init__(
        self,
        d_model: int,
        intermediate_size: int,
        moe_cfg: MoEConfig,
        max_loop_steps: int = 32,
        dropout: float = 0.0,
        capacity_factor: float = 1.5,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_routed_experts = moe_cfg.num_routed_experts
        self.num_shared_experts = moe_cfg.num_shared_experts
        self.top_k = min(moe_cfg.top_k, moe_cfg.num_routed_experts)
        self.use_aux_free_balancing = moe_cfg.use_aux_free_balancing
        self.bias_update_speed = moe_cfg.bias_update_speed
        self.router_z_loss_coef = moe_cfg.router_z_loss_coef
        self.aux_load_balance_coef = moe_cfg.aux_load_balance_coef
        self.step_conditioned_routing = moe_cfg.step_conditioned_routing
        self.capacity_factor = capacity_factor
        self.exact_dispatch_in_train = False

        active_slots = max(self.num_shared_experts + self.top_k, 1)
        exp_inter = moe_cfg.expert_intermediate_size or max(
            64, ((intermediate_size // active_slots) // 64) * 64
        )
        shared_inter = moe_cfg.shared_intermediate_size or (exp_inter * self.num_shared_experts)
        self.expert_intermediate_size = exp_inter
        self.shared_intermediate_size = shared_inter

        # Shared always-active expert
        self.shared_expert = (
            SwiGLU(d_model, shared_inter, dropout=dropout) if self.num_shared_experts > 0 else None
        )

        # Router linear projection + aux-free balancing bias buffer
        self.router = nn.Linear(d_model, self.num_routed_experts, bias=False)
        self.register_buffer("expert_bias", torch.zeros(self.num_routed_experts), persistent=True)

        # Optional per-loop-step learned routing bias for Looped MoE
        if self.step_conditioned_routing:
            self.step_router_bias = nn.Parameter(
                torch.zeros(max_loop_steps, self.num_routed_experts)
            )
        else:
            self.step_router_bias = None

        # Contiguous 3D batched routed expert weights for single-kernel torch.bmm execution!
        # Shapes: w_gate_up [E, D, 2*H], w_down [E, H, D]
        self.w_gate_up = nn.Parameter(
            torch.empty(self.num_routed_experts, d_model, 2 * exp_inter)
        )
        self.w_down = nn.Parameter(
            torch.empty(self.num_routed_experts, exp_inter, d_model)
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        nn.init.normal_(self.w_gate_up, mean=0.0, std=0.02)
        nn.init.normal_(self.w_down, mean=0.0, std=0.02)

    def _routed_decode_small(
        self, x_flat: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor
    ) -> torch.Tensor:
        """Exact sparse gather path for tiny decode batches (N <= 2, e.g. T=1 generation)."""
        # Gather only the top_k active expert weights per token: [N, K, D, 2H] / [N, K, H, D]
        w_gu = self.w_gate_up[topk_idx].to(x_flat.dtype)  # [N, K, D, 2H]
        w_dn = self.w_down[topk_idx].to(x_flat.dtype)  # [N, K, H, D]
        gate_up = torch.einsum("nd,nkdh->nkh", x_flat, w_gu)
        gate, up = gate_up.chunk(2, dim=-1)
        act = F.silu(gate) * up
        exp_out = torch.einsum("nkh,nkhd->nkd", act, w_dn)
        return (exp_out * topk_weights.to(exp_out.dtype).unsqueeze(-1)).sum(dim=1)

    def _routed_eval_exact(
        self, x_flat: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor
    ) -> torch.Tensor:
        """Exact zero-drop, zero-weight-copy dispatch for eval/prefill (not training)."""
        out = x_flat.new_zeros(x_flat.shape)
        w_dtype = x_flat.dtype
        for e in range(self.num_routed_experts):
            tok_idx, k_pos = torch.where(topk_idx == e)
            if tok_idx.numel() == 0:
                continue
            x_e = x_flat[tok_idx]
            gate_up = x_e @ self.w_gate_up[e].to(w_dtype)
            gate, up = gate_up.chunk(2, dim=-1)
            act = F.silu(gate) * up
            y_e = act @ self.w_down[e].to(w_dtype)
            w_e = topk_weights[tok_idx, k_pos].to(w_dtype).unsqueeze(-1)
            out.index_add_(0, tok_idx, y_e * w_e)
        return out

    def _routed_batched_bmm(
        self, x_flat: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor
    ) -> torch.Tensor:
        """Zero-graph-break capacity-padded batched torch.bmm dispatch across all E experts."""
        n_tokens, d_model = x_flat.shape
        e = self.num_routed_experts
        k = self.top_k
        m = n_tokens * k

        flat_exp = topk_idx.reshape(m)  # [M]
        flat_tok = (
            torch.arange(n_tokens, device=x_flat.device)
            .unsqueeze(1)
            .expand(n_tokens, k)
            .reshape(m)
        )
        flat_w = topk_weights.reshape(m).to(x_flat.dtype)

        # Static-shape per-expert slot assignment via one_hot + cumsum (no .any() / no dynamic where!)
        one_hot = F.one_hot(flat_exp, num_classes=e).to(torch.int32)  # [M, E]
        pos_in_exp = torch.cumsum(one_hot, dim=0) - 1  # [M, E]
        slot = pos_in_exp.gather(1, flat_exp.unsqueeze(1)).squeeze(1)  # [M]

        # Align capacity per expert to multiple of 16 for peak Tensor Core throughput
        raw_cap = int(math.ceil(self.capacity_factor * m / e))
        cap = max(16, ((raw_cap + 15) // 16) * 16)
        total_slots = e * cap

        valid = slot < cap  # [M]
        valid_f = valid.to(x_flat.dtype).unsqueeze(-1)  # [M, 1]
        # Spread any overflow across 256 dummy trash rows so CUDA atomicAdd never serializes on 1 row!
        n_trash = 256
        trash_idx = total_slots + (torch.arange(m, device=x_flat.device) & (n_trash - 1))
        safe_idx = torch.where(valid, flat_exp * cap + slot, trash_idx)

        # Scatter inputs into [E * cap + n_trash, D] -> slice to [E, cap, D]
        buf = x_flat.new_zeros(total_slots + n_trash, d_model)
        buf.index_add_(0, safe_idx, x_flat[flat_tok] * valid_f)
        exp_in = buf[:total_slots].view(e, cap, d_model)

        # ONE fused batched Tensor Core GEMM across all E experts simultaneously!
        gate_up = torch.bmm(exp_in, self.w_gate_up)  # [E, cap, 2*H]
        gate, up = gate_up.chunk(2, dim=-1)
        act = F.silu(gate) * up
        exp_out = self.dropout(torch.bmm(act, self.w_down))  # [E, cap, D]

        # Gather back (with zero trash rows at indices total_slots..total_slots+n_trash-1)
        out_padded = torch.cat(
            [exp_out.reshape(total_slots, d_model), exp_out.new_zeros(n_trash, d_model)], dim=0
        )
        gathered = out_padded[safe_idx] * (flat_w.unsqueeze(-1) * valid_f)
        routed_out = x_flat.new_zeros(n_tokens, d_model)
        routed_out.index_add_(0, flat_tok, gathered)
        return routed_out

    def forward(
        self, x: torch.Tensor, loop_step: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning ``(output, aux_loss)``."""
        bsz, seq_len, d_model = x.shape
        n_tokens = bsz * seq_len
        x_flat = x.reshape(n_tokens, d_model)

        # Compute router logits in fp32 for crisp gating stability
        logits = self.router(x_flat).float()
        if loop_step is not None and self.step_router_bias is not None:
            step_idx = min(loop_step, self.step_router_bias.shape[0] - 1)
            logits = logits + self.step_router_bias[step_idx].float()

        # Sigmoid gating (DeepSeek-V3 style)
        scores = torch.sigmoid(logits)
        selection_scores = (
            scores + self.expert_bias.float() if self.use_aux_free_balancing else scores
        )
        _, topk_idx = torch.topk(selection_scores, k=self.top_k, dim=-1)  # [N, K]
        topk_weights = torch.gather(scores, dim=-1, index=topk_idx)
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-8)

        # Track expert utilization & update aux-free bias without CPU-GPU sync or graph breaks
        if self.training and self.use_aux_free_balancing and not self.exact_dispatch_in_train:
            with torch.no_grad():
                counts = F.one_hot(topk_idx.reshape(-1), num_classes=self.num_routed_experts).float().sum(dim=0)
                avg_count = counts.mean().clamp(min=1e-6)
                sign_delta = torch.sign(avg_count - counts)
                self.expert_bias.add_(self.bias_update_speed * sign_delta)
                self.expert_bias.sub_(self.expert_bias.mean())

        # Optional sigmoid-safe router logit regularization & DeepSeek-V3 aux load balance loss.
        # Note: use symmetric logits^2 (not logsumexp^2) for sigmoid gating so unused experts
        # are never pushed to -30 where sigmoid saturates to 0 with vanishing gradients!
        aux_loss = x.new_zeros((), dtype=torch.float32)
        if self.training and self.router_z_loss_coef > 0.0:
            z_loss = logits.pow(2).mean()
            aux_loss = aux_loss + self.router_z_loss_coef * z_loss
        if self.training and self.aux_load_balance_coef > 0.0:
            probs = scores / (scores.sum(dim=-1, keepdim=True) + 1e-8)
            f_i = F.one_hot(topk_idx.reshape(-1), num_classes=self.num_routed_experts).float().sum(dim=0) / (
                n_tokens * self.top_k
            )
            p_i = probs.mean(dim=0)
            aux_loss = aux_loss + self.aux_load_balance_coef * self.num_routed_experts * (f_i * p_i).sum()

        # Dispatch routed experts:
        # - training: zero-graph-break capacity-padded batched bmm (torch.compile friendly)
        # - eval decode (N <= 2): exact sparse weight gather (reads only top_k experts)
        # - eval prefill / batch (N > 2): exact per-expert loop (zero drop, zero weight copy)
        if (not self.training) or self.exact_dispatch_in_train:
            if n_tokens <= 2 and not self.training:
                routed_out = self._routed_decode_small(x_flat, topk_idx, topk_weights)
            else:
                routed_out = self._routed_eval_exact(x_flat, topk_idx, topk_weights)
        else:
            routed_out = self._routed_batched_bmm(x_flat, topk_idx, topk_weights)

        out = routed_out.view(bsz, seq_len, d_model)
        if self.shared_expert is not None:
            out = out + self.shared_expert(x)

        return out, aux_loss
