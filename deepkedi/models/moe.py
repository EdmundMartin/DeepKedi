"""DeepSeek-V3 style Fine-Grained Mixture-of-Experts (MoE) with aux-loss-free balancing.

Features:
  - Always-active shared SwiGLU expert(s) to capture common knowledge.
  - Fine-grained routed SwiGLU experts with top-k sigmoid/normalized routing.
  - Auxiliary-loss-free dynamic bias balancing (updates per-expert routing bias without
    interfering with the main LM gradient!).
  - Optional loop-step-conditioned routing bias so Looped MoE models can dynamically
    activate different experts across recurrent iterations.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from deepkedi.config import MoEConfig
from deepkedi.models.layers import SwiGLU


class DeepSeekMoE(nn.Module):
    """Fine-grained Sparse MoE layer with shared expert and aux-loss-free balancing."""

    def __init__(
        self,
        d_model: int,
        intermediate_size: int,
        moe_cfg: MoEConfig,
        max_loop_steps: int = 32,
        dropout: float = 0.0,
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

        # Derive fine-grained expert intermediate size if not explicitly specified:
        # Target roughly ~1x dense intermediate active capacity across shared + top-k routed.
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

        # Batched expert weights: [E, D, 2*H] and [E, H, D] for clean ROCm execution
        self.experts = nn.ModuleList(
            [SwiGLU(d_model, exp_inter, dropout=dropout) for _ in range(self.num_routed_experts)]
        )

        # Diagnostic stats from latest forward pass
        self.last_load_cv: float = 0.0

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
        # Add aux-free dynamic bias ONLY for top-k selection, not for the gate weight values
        selection_scores = (
            scores + self.expert_bias.float() if self.use_aux_free_balancing else scores
        )
        _, topk_idx = torch.topk(selection_scores, k=self.top_k, dim=-1)  # [N, K]
        topk_weights = torch.gather(scores, dim=-1, index=topk_idx)
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-8)

        # Track expert utilization & update aux-free bias during training (no CPU-GPU sync!)
        with torch.no_grad():
            counts = torch.bincount(
                topk_idx.reshape(-1), minlength=self.num_routed_experts
            ).float()
            avg_count = counts.mean().clamp(min=1e-6)
            self._last_load_cv_tensor = counts.std() / avg_count
            if self.training and self.use_aux_free_balancing:
                # DeepSeek-V3 rule: nudge underloaded experts up, overloaded experts down
                sign_delta = torch.sign(avg_count - counts)
                self.expert_bias.add_(self.bias_update_speed * sign_delta)
                # Keep bias zero-centered so sigmoid doesn't drift
                self.expert_bias.sub_(self.expert_bias.mean())

        # Optional tiny router z-loss + optional classic aux load balance loss
        aux_loss = x.new_zeros((), dtype=torch.float32)
        if self.training and self.router_z_loss_coef > 0.0:
            z_loss = torch.logsumexp(logits, dim=-1).pow(2).mean()
            aux_loss = aux_loss + self.router_z_loss_coef * z_loss
        if self.training and self.aux_load_balance_coef > 0.0:
            probs = F.softmax(logits, dim=-1)
            f_i = torch.bincount(
                topk_idx.reshape(-1), minlength=self.num_routed_experts
            ).float() / (n_tokens * self.top_k)
            p_i = probs.mean(dim=0)
            aux_loss = aux_loss + self.aux_load_balance_coef * self.num_routed_experts * (f_i * p_i).sum()

        # Dispatch tokens to routed experts
        routed_out = torch.zeros_like(x_flat)
        topk_weights_cast = topk_weights.to(x_flat.dtype)

        for e_idx, expert in enumerate(self.experts):
            # Find (token_idx, k_slot) assigned to expert e_idx
            mask = topk_idx == e_idx
            if not mask.any():
                continue
            token_indices, slot_indices = torch.where(mask)
            exp_in = x_flat[token_indices]
            exp_out = expert(exp_in)
            w = topk_weights_cast[token_indices, slot_indices].unsqueeze(-1)
            routed_out.index_add_(0, token_indices, exp_out * w)

        out = routed_out.view(bsz, seq_len, d_model)
        if self.shared_expert is not None:
            out = out + self.shared_expert(x)

        return out, aux_loss
