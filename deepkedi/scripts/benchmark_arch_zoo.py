"""CLI: Head-to-head architecture bake-off across all 8 DeepKedi architectures.

Benchmarks ALL architectures (Dense, Looped Dense, MoE, Looped MoE, MLA, Hybrid GLA,
Looped MLA, mHC-Dense) on:
  1. Real FineWeb-Edu language modeling (val loss, BPB, PPL, tok/s, TFLOP/s, VRAM, KV bytes)
  2. Test-time loop scaling (evaluating trained looped models at K=2,3,4,6,8 without retraining)
  3. Multi-Hop State Tracking (in-distribution + OOD depth extrapolation + loop scaling)
  4. Associative Key-Value Needle Recall
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader

from deepkedi.config import TrainConfig
from deepkedi.data import (
    MemmapLMDataset,
    generate_multihop_dataset,
    generate_recall_dataset,
    load_shard_metadata,
)
from deepkedi.eval import eval_test_time_loop_scaling, train_and_eval_probe_task
from deepkedi.models import ALL_ARCHITECTURES, DeepKediForCausalLM, build_arch_config
from deepkedi.tokenizer import DeepKediTokenizer
from deepkedi.train import clear_gpu_memory, run_pretrain


def main() -> None:
    parser = argparse.ArgumentParser(description="DeepKedi Wide Architecture Zoo Bake-Off")
    parser.add_argument("--data-dir", type=str, default="data/fineweb_edu")
    parser.add_argument("--output-dir", type=str, default="runs/arch_zoo_bakeoff")
    parser.add_argument("--scale", type=str, default="nano", choices=["tiny", "nano", "micro", "small", "base"])
    parser.add_argument("--archs", nargs="+", default=list(ALL_ARCHITECTURES))
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--iso-flops", action="store_true", help="Match total training FLOPs to the Dense baseline instead of fixed tokens/steps.")
    parser.add_argument("--optimizer", type=str, default="muon_adamw", choices=["adamw", "muon_adamw"])
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--muon-lr", type=float, default=1.5e-2)
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--num-loops", type=int, default=4)
    parser.add_argument("--skip-probes", action="store_true")
    parser.add_argument("--probe-steps", type=int, default=220)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = load_shard_metadata(data_dir)
    tok = DeepKediTokenizer.from_pretrained(meta.tokenizer_dir)
    train_ds = MemmapLMDataset(data_dir / "train.bin", seq_len=args.seq_len, dtype=meta.dtype)
    val_ds = MemmapLMDataset(data_dir / "val.bin", seq_len=args.seq_len, dtype=meta.dtype)
    val_loader = DataLoader(val_ds, batch_size=args.micro_batch, shuffle=False, drop_last=True)

    # Compute Dense baseline FLOP budget if --iso-flops is requested
    target_flops: float | None = None
    if args.iso_flops:
        ref_cfg = build_arch_config("dense", scale=args.scale, vocab_size=tok.vocab_size, max_seq_len=args.seq_len)
        ref_model = DeepKediForCausalLM(ref_cfg)
        toks_per_step = args.micro_batch * args.grad_accum * args.seq_len
        target_flops = ref_model.estimate_flops_per_token(args.seq_len) * toks_per_step * args.steps
        print(f"[Bake-Off] Iso-FLOP mode enabled: budget = {target_flops / 1e15:.4f} PFLOPs (Dense {args.steps} steps)")
        del ref_model

    lm_results: list[dict[str, Any]] = []
    loop_scaling_results: dict[str, list[dict[str, Any]]] = {}

    print("\n================ PHASE 1: FINEWEB-EDU PRETRAINING BAKE-OFF ================\n")
    for arch in args.archs:
        cfg = build_arch_config(
            arch,
            scale=args.scale,
            vocab_size=tok.vocab_size,
            max_seq_len=args.seq_len,
            num_loops=args.num_loops,
        )
        # Enable randomized loop training (K-1..K+1) on looped models for smooth test-time scaling
        if cfg.loop.enabled:
            cfg.loop.train_loop_min = max(2, args.num_loops - 1)
            cfg.loop.train_loop_max = args.num_loops + 1

        model = DeepKediForCausalLM(cfg)
        tcfg = TrainConfig(
            run_name=f"{arch}_{args.scale}",
            output_dir=str(out_dir),
            seq_len=args.seq_len,
            micro_batch_size=args.micro_batch,
            grad_accum_steps=args.grad_accum,
            max_steps=args.steps,
            optimizer=args.optimizer,
            learning_rate=args.lr,
            muon_lr=args.muon_lr,
            dtype=args.dtype,
            warmup_steps=max(15, args.steps // 10),
            eval_interval=max(50, args.steps // 4),
            eval_steps=20,
        )
        res = run_pretrain(
            model,
            train_ds,
            val_ds,
            tcfg,
            shard_meta=meta,
            max_flops=target_flops,
            save_final=True,
            verbose=True,
        )
        lm_results.append(res.to_dict())

        # Test-time compute scaling sweep for looped models
        if model.is_looped:
            ks = sorted(set([2, 3, args.num_loops, args.num_loops + 2, args.num_loops + 4]))
            tts = eval_test_time_loop_scaling(
                model,
                val_loader,
                loop_counts=ks,
                dtype_name=args.dtype,
                max_batches=20,
                bytes_per_token=meta.bytes_per_token,
            )
            loop_scaling_results[arch] = tts
            summary_str = ", ".join(f"K={r['num_loops']}: {r['val_loss']:.4f}" for r in tts)
            print(f"  [Test-Time Loop Scaling] {arch} -> {summary_str}")

        del model
        clear_gpu_memory()

    # Phase 2: Algorithmic Multi-Hop Reasoning & Key-Value Recall Probes
    multihop_results: list[dict[str, Any]] = []
    recall_results: list[dict[str, Any]] = []

    if not args.skip_probes:
        print("\n================ PHASE 2: MULTI-HOP REASONING & RECALL PROBES ================\n")
        mh_train = generate_multihop_dataset(2000, min_hops=2, max_hops=4, seed=42)
        mh_eval_id = generate_multihop_dataset(100, min_hops=2, max_hops=4, seed=101)
        mh_eval_ood = generate_multihop_dataset(100, min_hops=5, max_hops=6, seed=202)

        rc_train = generate_recall_dataset(2000, n_pairs=6, distractor_len=18, seed=42)
        rc_eval_id = generate_recall_dataset(100, n_pairs=6, distractor_len=18, seed=303)
        rc_eval_ood = generate_recall_dataset(100, n_pairs=10, distractor_len=28, seed=404)

        for arch in args.archs:
            # Multi-hop reasoning probe (tiny scale for fast, clean architectural signal)
            cfg_mh = build_arch_config(arch, scale="tiny", vocab_size=tok.vocab_size, max_seq_len=256, num_loops=4)
            if cfg_mh.loop.enabled:
                cfg_mh.loop.train_loop_min = 3
                cfg_mh.loop.train_loop_max = 5
            model_mh = DeepKediForCausalLM(cfg_mh)
            r_mh = train_and_eval_probe_task(
                model_mh,
                tok,
                mh_train,
                mh_eval_id,
                mh_eval_ood,
                steps=args.probe_steps,
                batch_size=32,
                lr=1.5e-3,
                dtype_name=args.dtype,
                loop_extrapolation_ks=[2, 4, 6, 8],
            )
            multihop_results.append(r_mh)
            print(f"  [Multi-Hop] {arch:14s} | ID={r_mh['id_acc']:.2%} | OOD(5-6 hops)={r_mh['ood_acc']:.2%} | {r_mh.get('ood_loop_scaling', '')}")
            del model_mh
            clear_gpu_memory()

            # Associative key-value recall probe
            cfg_rc = build_arch_config(arch, scale="tiny", vocab_size=tok.vocab_size, max_seq_len=256, num_loops=4)
            model_rc = DeepKediForCausalLM(cfg_rc)
            r_rc = train_and_eval_probe_task(
                model_rc,
                tok,
                rc_train,
                rc_eval_id,
                rc_eval_ood,
                steps=args.probe_steps,
                batch_size=32,
                lr=1.5e-3,
                dtype_name=args.dtype,
                loop_extrapolation_ks=[2, 4, 6],
            )
            recall_results.append(r_rc)
            print(f"  [Recall]    {arch:14s} | ID={r_rc['id_acc']:.2%} | OOD(10 pairs)={r_rc['ood_acc']:.2%}")
            del model_rc
            clear_gpu_memory()

    # Save complete benchmark report
    report_data = {
        "scale": args.scale,
        "iso_flops": args.iso_flops,
        "lm_results": lm_results,
        "test_time_loop_scaling": loop_scaling_results,
        "multihop_results": multihop_results,
        "recall_results": recall_results,
    }
    (out_dir / "bakeoff_results.json").write_text(json.dumps(report_data, indent=2), encoding="utf-8")

    # Pretty markdown summary
    md = [
        f"# DeepKedi Architecture Zoo Bake-Off (`scale={args.scale}`, `iso_flops={args.iso_flops}`)",
        "",
        "## 1. FineWeb-Edu Language Modeling",
        "",
        "| Rank | Arch | Total Params | Active Non-Emb | Eff. Depth | Tokens | PFLOPs | Val Loss | Val BPB | Val PPL | Tok/s | VRAM (MB) | KV Bytes/Tok |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    sorted_lm = sorted(lm_results, key=lambda r: r["final_val_loss"])
    for rank, r in enumerate(sorted_lm, start=1):
        md.append(
            f"| {rank} | `{r['arch_family']}` | {r['total_params']/1e6:.2f}M | "
            f"{r['active_non_emb_params']/1e6:.2f}M | {r['effective_depth']} | "
            f"{r['tokens_seen']/1e6:.2f}M | {r['total_flops']/1e15:.3f} | "
            f"**{r['final_val_loss']:.4f}** | {r['final_val_bpb']:.4f} | {r['final_val_ppl']:.1f} | "
            f"{r['tokens_per_sec']:.0f} | {r['peak_vram_mb']:.0f} | {r['kv_bytes_per_tok']} |"
        )

    if loop_scaling_results:
        md.extend(["", "## 2. Test-Time Loop Scaling (Zero Retraining)", ""])
        for arch, rows in loop_scaling_results.items():
            row_str = " | ".join(f"K={r['num_loops']} (d={r['effective_depth']}): **{r['val_loss']:.4f}**" for r in rows)
            md.append(f"- `{arch}`: {row_str}")

    if multihop_results:
        md.extend([
            "",
            "## 3. Algorithmic Multi-Hop State Tracking & Associative Recall",
            "",
            "| Arch | Multi-Hop ID (2-4 hops) | Multi-Hop OOD (5-6 hops) | OOD Loop Scaling | Recall ID (6 pairs) | Recall OOD (10 pairs) |",
            "|---|---:|---:|---|---:|---:|",
        ])
        rc_map = {r["arch"]: r for r in recall_results}
        for r in multihop_results:
            rc = rc_map.get(r["arch"], {})
            ls = r.get("ood_loop_scaling", "-")
            md.append(
                f"| `{r['arch']}` | {r['id_acc']:.1%} | {r['ood_acc']:.1%} | `{ls}` | "
                f"{rc.get('id_acc', 0.0):.1%} | {rc.get('ood_acc', 0.0):.1%} |"
            )

    md_text = "\n".join(md) + "\n"
    (out_dir / "bakeoff_report.md").write_text(md_text, encoding="utf-8")
    print(f"\nSaved full bake-off report to {out_dir / 'bakeoff_report.md'}")


if __name__ == "__main__":
    main()
