"""Optimizers (AdamW & Muon+AdamW hybrid) and LR schedules (Cosine & WSD)."""

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn


def _newton_schulz_5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Fast quintic Newton-Schulz orthogonalization for 2D matrices & 3D batched MoE weights."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.float()
    transposed = False
    if x.size(-2) > x.size(-1):
        x = x.mT
        transposed = True
    # Normalize each matrix slice independently along the last two dims
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        a_mat = x @ x.mT
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.mT
    return x.to(g.dtype)


class MuonAdamW(torch.optim.Optimizer):
    """Hybrid Muon (orthogonalized momentum for hidden 2D matrices) + AdamW optimizer.

    Applies Muon to 2D hidden projection weights (attention/FFN/MoE) and AdamW to
    embeddings, LM head, norms, biases, and 1D parameters. Consistently accelerates
    convergence on small-to-medium LLMs while remaining pure PyTorch (ROCm-safe!).
    """

    def __init__(
        self,
        muon_params: list[nn.Parameter],
        adam_decay_params: list[nn.Parameter],
        adam_nodecay_params: list[nn.Parameter],
        lr: float = 6e-4,
        muon_lr: float = 1.5e-2,
        weight_decay: float = 0.1,
        betas: tuple[float, float] = (0.9, 0.95),
        muon_momentum: float = 0.95,
    ) -> None:
        param_groups = [
            {"params": muon_params, "kind": "muon", "lr": muon_lr, "weight_decay": weight_decay, "momentum": muon_momentum},
            {"params": adam_decay_params, "kind": "adamw", "lr": lr, "weight_decay": weight_decay, "betas": betas},
            {"params": adam_nodecay_params, "kind": "adamw", "lr": lr, "weight_decay": 0.0, "betas": betas},
        ]
        super().__init__(param_groups, defaults={})

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            kind = group["kind"]
            lr = group["lr"]
            wd = group["weight_decay"]

            if kind == "muon":
                mom = group["momentum"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(g)
                    buf = st["buf"]
                    buf.mul_(mom).add_(g)
                    # Nesterov lookahead
                    g_nest = g.add(buf, alpha=mom)
                    ortho = _newton_schulz_5(g_nest, steps=5)
                    # RMS-matching aspect ratio scaling (handles both 2D and 3D batched MoE tensors)
                    scale = 0.2 * math.sqrt(max(p.shape[-2], p.shape[-1]))
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(ortho, alpha=-lr * scale)
            else:
                b1, b2 = group["betas"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.float()
                    st = self.state[p]
                    if "step" not in st:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    st["step"] += 1
                    m, v = st["exp_avg"], st["exp_avg_sq"]
                    m.mul_(b1).add_(g, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    bc1 = 1.0 - b1 ** st["step"]
                    bc2 = 1.0 - b2 ** st["step"]
                    step_size = lr / bc1
                    denom = (v.sqrt() / math.sqrt(bc2)).add_(1e-8)
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_((-step_size * (m / denom)).to(p.dtype))
        return loss


def build_optimizer(
    model: nn.Module,
    optimizer_name: str = "adamw",
    lr: float = 6e-4,
    muon_lr: float = 1.5e-2,
    weight_decay: float = 0.1,
    beta1: float = 0.9,
    beta2: float = 0.95,
) -> torch.optim.Optimizer:
    """Build cleanly partitioned AdamW or Muon+AdamW optimizer (deduplicating tied params)."""
    seen: set[int] = set()
    muon_params: list[nn.Parameter] = []
    decay_params: list[nn.Parameter] = []
    nodecay_params: list[nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad or p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        is_emb_or_head = (
            ("embed_tokens" in name)
            or ("lm_head" in name)
            or ("step_embed" in name)
            or ("router" in name)
        )
        if p.ndim < 2 or "norm" in name or "bias" in name or "mhc" in name:
            nodecay_params.append(p)
        elif optimizer_name == "muon_adamw" and p.ndim in {2, 3} and not is_emb_or_head:
            muon_params.append(p)
        else:
            decay_params.append(p)

    if optimizer_name == "muon_adamw" and muon_params:
        return MuonAdamW(
            muon_params=muon_params,
            adam_decay_params=decay_params,
            adam_nodecay_params=nodecay_params,
            lr=lr,
            muon_lr=muon_lr,
            weight_decay=weight_decay,
            betas=(beta1, beta2),
        )

    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(beta1, beta2),
        eps=1e-8,
    )


def build_lr_schedule(
    schedule_type: str,
    max_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.1,
    wsd_decay_frac: float = 0.2,
) -> Callable[[int], float]:
    """Return a multiplier function ``mult(step) -> float`` in ``[min_lr_ratio, 1.0]``."""
    warmup = max(1, min(warmup_steps, max_steps // 2))
    decay_steps = max(1, int(max_steps * wsd_decay_frac))
    stable_end = max(warmup, max_steps - decay_steps)

    def _mult(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        if schedule_type == "wsd":
            if step < stable_end:
                return 1.0
            progress = min(1.0, (step - stable_end) / max(1, max_steps - stable_end))
            return 1.0 - (1.0 - min_lr_ratio) * progress
        # Cosine annealing
        progress = min(1.0, (step - warmup) / max(1, max_steps - warmup))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return _mult
