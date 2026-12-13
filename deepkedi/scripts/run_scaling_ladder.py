"""CLI: Multi-scale Chinchilla-style Scaling Law Ladder (Looped vs Non-Looped)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from deepkedi.config import TrainConfig
from deepkedi.data import MemmapLMDataset, load_shard_metadata
from deepkedi.eval import fit_power_law, format_scaling_report
from deepkedi.models import DeepKediForCausalLM, build_arch_config
from deepkedi.tokenizer import DeepKediTokenizer
from deepkedi.train import clear_gpu_memory, run_pretrain


def main() -> None:
    parser = argparse.ArgumentParser(description="DeepKedi Scaling Law Demonstration")
    parser.add_argument("--data-dir", type=str, default="data/fineweb_edu")
    parser.add_argument("--output-dir", type=str, default="runs/scaling_ladder")
    parser.add_argument("--archs", nargs="+", default=["dense", "looped_dense", "moe"])
    parser.add_argument("--scales", nargs="+", default=["tiny", "nano", "micro", "small"])
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--tokens-per-param", type=float, default=0.35, help="Proportional token scaling multiplier per rung (scaled by base_tokens).")
    parser.add_argument("--base-steps", type=int, default=180, help="Steps for the smallest rung; scales up smoothly with model size.")
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--optimizer", type=str, default="muon_adamw", choices=["adamw", "muon_adamw"])
    parser.add_argument("--dtype", type=str, default="bf16")
    parser.add_argument("--deep-supervision", type=float, default=0.0, help="Intermediate loop supervision weight (0.0 for maximum training speed).")
    parser.add_argument("--resume", action="store_true", help="Reuse existing summary.json checkpoints when present.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = load_shard_metadata(data_dir)
    tok = DeepKediTokenizer.from_pretrained(meta.tokenizer_dir)
    train_ds = MemmapLMDataset(data_dir / "train.bin", seq_len=args.seq_len, dtype=meta.dtype)
    val_ds = MemmapLMDataset(data_dir / "val.bin", seq_len=args.seq_len, dtype=meta.dtype)

    # Smooth compute progression across rungs (Chinchilla-style: scale both N and D)
    scale_step_mult = {"tiny": 1.0, "nano": 1.4, "mini": 1.65, "micro": 1.9, "small": 2.5, "base": 3.0}
    scale_lr = {"tiny": 1.2e-3, "nano": 9e-4, "mini": 8e-4, "micro": 7e-4, "small": 5e-4, "base": 3.5e-4}

    ladder_rows: list[dict[str, Any]] = []
    by_arch: dict[str, list[dict[str, Any]]] = {a: [] for a in args.archs}

    for arch in args.archs:
        print(f"\n================ SCALING LADDER: {arch.upper()} ================\n")
        for scale in args.scales:
            run_name = f"{arch}_{scale}"
            existing_summary = out_dir / run_name / "summary.json"
            if args.resume and existing_summary.exists():
                row = json.loads(existing_summary.read_text(encoding="utf-8"))
                row["arch"] = arch
                row["scale"] = scale
                ladder_rows.append(row)
                by_arch[arch].append(row)
                print(
                    f"  [RESUME] Loaded {run_name}: params={row['total_params']/1e6:.2f}M | "
                    f"flops={row['total_flops']/1e15:.4f} PF | val={row['final_val_loss']:.4f}"
                )
                continue

            cfg = build_arch_config(arch, scale=scale, vocab_size=tok.vocab_size, max_seq_len=args.seq_len)
            if cfg.loop.enabled:
                cfg.loop.deep_supervision_weight = args.deep_supervision
            model = DeepKediForCausalLM(cfg)
            steps = int(round(args.base_steps * scale_step_mult.get(scale, 1.5)))
            mb = args.micro_batch if scale != "base" else max(4, args.micro_batch // 2)
            ga = max(1, (args.micro_batch * args.grad_accum) // mb)

            tcfg = TrainConfig(
                run_name=run_name,
                output_dir=str(out_dir),
                seq_len=args.seq_len,
                micro_batch_size=mb,
                grad_accum_steps=ga,
                max_steps=steps,
                optimizer=args.optimizer,
                learning_rate=scale_lr.get(scale, 6e-4),
                muon_lr=1.5e-2 if scale in {"tiny", "nano"} else 1.0e-2,
                dtype=args.dtype,
                grad_checkpointing=(scale == "base"),
                warmup_steps=max(15, steps // 10),
                eval_interval=max(40, steps // 4),
                eval_steps=20,
            )
            res = run_pretrain(model, train_ds, val_ds, tcfg, shard_meta=meta, save_final=True, verbose=True)
            row = res.to_dict()
            row["arch"] = arch
            row["scale"] = scale
            ladder_rows.append(row)
            by_arch[arch].append(row)

            del model
            clear_gpu_memory()

    # Fit power-law curves L(C) and L(N) per architecture
    arch_fits: dict[str, dict[str, Any]] = {}
    arch_fits_json: dict[str, dict[str, Any]] = {}
    for arch, rows in by_arch.items():
        if len(rows) < 2:
            continue
        flops_fit = fit_power_law(
            [r["total_flops"] for r in rows],
            [r["final_val_loss"] for r in rows],
            x_name="flops",
        )
        params_fit = fit_power_law(
            [r["total_params"] for r in rows],
            [r["final_val_loss"] for r in rows],
            x_name="params",
        )
        arch_fits[arch] = {"flops": flops_fit, "params": params_fit}
        arch_fits_json[arch] = {"flops": flops_fit.to_dict(), "params": params_fit.to_dict()}

    report_md = format_scaling_report(arch_fits, ladder_rows)
    (out_dir / "scaling_report.md").write_text(report_md, encoding="utf-8")
    (out_dir / "scaling_results.json").write_text(
        json.dumps({"ladder_rows": ladder_rows, "fits": arch_fits_json}, indent=2),
        encoding="utf-8",
    )
    print("\n" + report_md)
    print(f"Saved scaling report to {out_dir / 'scaling_report.md'}")


if __name__ == "__main__":
    main()
