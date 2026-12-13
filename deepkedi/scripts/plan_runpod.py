"""CLI: Compute exact $20 RunPod budget, GPU, token, and architecture sizing plans."""

from __future__ import annotations

import argparse

from deepkedi.models import FLAGSHIP_PRESETS, RUNPOD_GPUS, estimate_runpod_plan


def main() -> None:
    parser = argparse.ArgumentParser(description="DeepKedi RunPod budget & sizing planner.")
    parser.add_argument("--budget", type=float, default=20.0)
    parser.add_argument("--gpu", type=str, default="H100_SXM", choices=list(RUNPOD_GPUS))
    parser.add_argument("--preset", type=str, default="deepkedi-216m-a98m-mla-moe", choices=FLAGSHIP_PRESETS)
    parser.add_argument("--secure-cloud", action="store_true")
    args = parser.parse_args()

    print(f"\n=== DeepKedi Flagship Presets on {args.gpu} (${args.budget:.0f} budget: 85% pretrain / 15% SFT+RL) ===")
    for p in FLAGSHIP_PRESETS:
        r = estimate_runpod_plan(p, args.gpu, args.budget, use_secure_cloud=args.secure_cloud)
        print(
            f"{r['preset']:28s} | tot={r['total_params_M']:6.1f}M | act={r['active_params_M']:5.1f}M | "
            f"eD={r['effective_depth']:2d} | {r['pretrain_tokens_B']:4.2f}B tok ({r['tokens_per_active_param']:4.1f}x act) | "
            f"{r['pretrain_hours']:.1f}h+{r['posttrain_hours']:.1f}h | KV={r['kv_bytes_per_tok']:5d}B | "
            f"BF16={r['bf16_weights_gb']:.2f}GB / Q4={r['q4_weights_gb']:.2f}GB"
        )

    print(f"\n=== GPU Comparison for {args.preset} (${args.budget:.0f} budget) ===")
    for g in ["B200", "H100_SXM", "H100_PCIE", "RTX_5090", "A100_SXM", "RTX_4090"]:
        r = estimate_runpod_plan(args.preset, g, args.budget, use_secure_cloud=args.secure_cloud)
        print(
            f"{r['gpu']:18s} | ${r['usd_per_hr']:.2f}/hr | {r['pretrain_hours']:5.1f}h pretrain | "
            f"{r['total_eflops']:5.2f} EF | {r['pretrain_tokens_B']:5.2f}B tok "
            f"({r['tokens_per_active_param']:4.1f}x act, {r['tokens_per_total_param']:4.1f}x tot)"
        )


if __name__ == "__main__":
    main()
