"""Chinchilla / Kaplan Power-Law Scaling Analysis for DeepKedi.

Fits power laws of the form:
    L(x) = L_inf + A * x^(-alpha)
where ``x`` is either total compute FLOPs ``C`` or parameter count ``N``, using
profiled irreducible-loss search + exact log-linear ordinary least squares (pure NumPy,
zero extra dependencies!).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np


@dataclass
class PowerLawFit:
    x_name: str
    l_inf: float
    coeff_a: float
    exponent_alpha: float
    r_squared: float
    rmse: float
    points_x: list[float]
    points_y: list[float]
    predicted_y: list[float]

    def predict(self, x: float) -> float:
        return float(self.l_inf + self.coeff_a * (x ** (-self.exponent_alpha)))

    def to_dict(self) -> dict:
        return asdict(self)


def fit_power_law(
    xs: Sequence[float],
    ys: Sequence[float],
    x_name: str = "flops",
    l_inf_grid_size: int = 300,
) -> PowerLawFit:
    """Fit ``y = L_inf + A * x^(-alpha)`` with ``L_inf >= 0, A > 0, alpha > 0``."""
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    assert len(x) >= 2 and len(x) == len(y), "Need at least 2 (x, y) observations"

    order = np.argsort(x)
    x = x[order]
    y = y[order]

    y_min = float(y.min())
    # Search candidate irreducible floors L_inf in [0, 0.95 * y_min]
    candidates = np.linspace(0.0, max(0.0, y_min * 0.95), l_inf_grid_size)
    log_x = np.log(x)

    best_rmse = float("inf")
    best_params = (0.0, 1.0, 0.05)

    for l0 in candidates:
        diff = y - l0
        if np.any(diff <= 1e-6):
            continue
        log_diff = np.log(diff)
        # Linear regression: log(y - l0) = log(A) - alpha * log(x)
        slope, intercept = np.polyfit(log_x, log_diff, 1)
        alpha = -float(slope)
        if alpha <= 1e-4 or alpha > 2.0:
            continue
        a_val = float(np.exp(intercept))
        pred = l0 + a_val * (x ** (-alpha))
        rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
        if rmse < best_rmse:
            best_rmse = rmse
            best_params = (float(l0), a_val, alpha)

    l_inf, coeff_a, alpha = best_params
    pred = l_inf + coeff_a * (x ** (-alpha))
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 1.0

    return PowerLawFit(
        x_name=x_name,
        l_inf=round(l_inf, 4),
        coeff_a=coeff_a,
        exponent_alpha=round(alpha, 5),
        r_squared=round(r2, 5),
        rmse=round(best_rmse, 5),
        points_x=[float(v) for v in x],
        points_y=[float(v) for v in y],
        predicted_y=[round(float(v), 4) for v in pred],
    )


def format_scaling_report(
    arch_fits: dict[str, dict[str, PowerLawFit]],
    ladder_rows: list[dict],
) -> str:
    """Format a Markdown report summarizing scaling-law fits and extrapolations."""
    lines = [
        "# DeepKedi Scaling Law Report",
        "",
        "## Scaling Ladder Observations",
        "",
        "| Architecture | Scale | Total Params | Active Non-Emb | Eff. Depth | Tokens | Compute (PFLOPs) | Val Loss | Val BPB | Val PPL | Tok/s | Peak VRAM (MB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ladder_rows:
        lines.append(
            f"| `{r['arch']}` | `{r['scale']}` | {r['total_params']/1e6:.2f}M | "
            f"{r['active_non_emb_params']/1e6:.2f}M | {r['effective_depth']} | "
            f"{r['tokens_seen']/1e6:.2f}M | {r['total_flops']/1e15:.3f} | "
            f"**{r['final_val_loss']:.4f}** | {r['final_val_bpb']:.4f} | "
            f"{r['final_val_ppl']:.1f} | {r['tokens_per_sec']:.0f} | {r['peak_vram_mb']:.0f} |"
        )

    lines.extend(["", "## Power-Law Fits: $L(C) = L_\\infty + A \\cdot C^{-\\alpha}$", ""])
    lines.append(
        "| Architecture | Fit Axis | $L_\\infty$ | Exponent $\\alpha$ | $R^2$ | RMSE | Pred @ 100M / 1e18 FLOPs | Pred @ 1B / 1e20 FLOPs |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for arch, fits in arch_fits.items():
        for axis, fit in fits.items():
            if axis == "flops":
                p1 = fit.predict(1e18)
                p2 = fit.predict(1e20)
            else:
                p1 = fit.predict(1e8)
                p2 = fit.predict(1e9)
            lines.append(
                f"| `{arch}` | {axis} | {fit.l_inf:.3f} | {fit.exponent_alpha:.4f} | "
                f"{fit.r_squared:.4f} | {fit.rmse:.4f} | {p1:.3f} | {p2:.3f} |"
            )

    return "\n".join(lines) + "\n"
