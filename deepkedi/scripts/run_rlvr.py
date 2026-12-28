"""Unified 3-Phase Cloud RLVR + Online RFT Launcher for DeepKedi-376M-A149M.

Phases (run individually via --phase r1|r2|rft|r3 or end-to-end via --phase all):
  - ``r1``  (Phase 1): 10-domain Dr. GRPO + DAPO @ 256 tok (broad skill sharpening)
  - ``r2``  (Phase 2): Harder-weighted RLVR @ 512 tok, G=12 (long-horizon CoT + trace harvesting)
  - ``rft`` (Phase 2.5): Online Rejection-Sampled Fine-Tuning on harvested >=0.90 traces + 20% replay
  - ``r3``  (Phase 3): Tight-KL final polish @ 384 tok against the new RFT reference policy

Includes automatic 5% Pretraining/SFT Replay NLL anchoring, graceful wall-clock saving,
and optional Hugging Face Hub checkpoint syncing to a private runs repository.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import torch
from torch.utils.data import DataLoader

from deepkedi.data.datasets import PackedSFTDataset, collate_sft_batch
from deepkedi.data.grpo_tasks import EXTENDED_TOOLS
from deepkedi.data.rlvr_tasks import (
    DOMAIN_WEIGHTS,
    generate_rlvr_eval_suite,
    generate_rlvr_prompts,
)
from deepkedi.train.rlvr import RLVRConfig, RLVRTrainer, build_replay_blocks
from deepkedi.train.rocm_utils import (
    configure_rocm_env,
    get_autocast_ctx,
    get_device,
    load_checkpoint,
    save_checkpoint,
    seed_everything,
)
from deepkedi.tokenizer import DeepKediTokenizer


PHASE2_HARD_WEIGHTS: dict[str, float] = {
    "code": 0.26,
    "math": 0.24,
    "mc_reasoning": 0.14,
    "code_debug": 0.10,
    "logic": 0.10,
    "ifeval": 0.06,
    "tool": 0.04,
    "reading": 0.03,
    "extract": 0.02,
    "verify": 0.01,
}


def load_replay_texts(replay_json: Path | None, n_max: int = 1200, seed: int = 42) -> list[str]:
    """Load raw pretraining/SFT replay texts from local SFT mix cache or HuggingFace fallback."""
    rng = random.Random(seed)
    texts: list[str] = []
    if replay_json is not None and replay_json.exists():
        data = json.loads(replay_json.read_text(encoding="utf-8"))
        for ex in data:
            if "raw_text" in ex and len(str(ex["raw_text"])) >= 200:
                texts.append(str(ex["raw_text"]))
        if len(texts) < n_max:
            # Also sample clean assistant chat responses as SFT calibration anchors
            for ex in data:
                if "messages" in ex and len(texts) < n_max:
                    joined = "\n".join(str(m.get("content", "")) for m in ex["messages"])
                    if len(joined) >= 200:
                        texts.append(joined)
    if not texts:
        try:
            from datasets import load_dataset
            ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
            for row in ds:
                t = str(row.get("text", "")).strip()
                if len(t) >= 400:
                    texts.append(t)
                if len(texts) >= n_max:
                    break
        except Exception as exc:
            print(f"[Replay] Warning: could not stream FineWeb-Edu replay ({exc}); continuing without replay.", flush=True)
    rng.shuffle(texts)
    return texts[:n_max]


def make_hf_sync_callback(hf_repo: str | None, hf_subdir: str) -> Any:
    if not hf_repo:
        return None
    from huggingface_hub import HfApi
    api = HfApi()

    def _cb(ckpt_dir: Path, step: int, rollouts: int) -> None:
        try:
            path_in_repo = f"{hf_subdir}/{ckpt_dir.parent.name}/{ckpt_dir.name}"
            api.upload_folder(
                folder_path=str(ckpt_dir),
                repo_id=hf_repo,
                repo_type="model",
                path_in_repo=path_in_repo,
                commit_message=f"Sync {ckpt_dir.parent.name}/{ckpt_dir.name} (step={step}, rollouts={rollouts})",
            )
            # Also sync parent report/history json & harvested traces if present
            for fname in ("rlvr_history.json", "rlvr_report.json", "rft_verified_traces.jsonl"):
                fp = ckpt_dir.parent / fname
                if fp.exists():
                    api.upload_file(
                        path_or_fileobj=str(fp),
                        path_in_repo=f"{hf_subdir}/{ckpt_dir.parent.name}/{fname}",
                        repo_id=hf_repo,
                        repo_type="model",
                        commit_message=f"Sync {fname} (step={step})",
                    )
            print(f"[HF Sync] Uploaded {path_in_repo} to {hf_repo}", flush=True)
        except Exception as exc:
            print(f"[HF Sync] Warning: sync failed ({exc})", flush=True)

    return _cb


def run_rft_refresh(
    checkpoint_dir: Path,
    tokenizer: DeepKediTokenizer,
    harvest_files: list[Path],
    replay_texts: list[str],
    output_dir: Path,
    steps: int = 150,
    lr: float = 1.2e-5,
    batch_size: int = 2,
    grad_accum: int = 8,
    seq_len: int = 2048,
    dtype_name: str = "bf16",
    grad_checkpointing: bool = True,
    seed: int = 42,
) -> Path:
    """Phase 2.5 Online Rejection-Sampled Fine-Tuning (RFT) on verified traces + 20% replay."""
    seed_everything(seed)
    rng = random.Random(seed)
    device = get_device()
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & domain-cap harvested verified traces so no single easy domain dominates
    by_domain: dict[str, list[dict[str, Any]]] = {}
    for hf in harvest_files:
        if not hf.exists():
            continue
        for ln in hf.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
                dom = rec.get("domain", "unknown")
                ex: dict[str, Any] = {"messages": rec["messages"]}
                if rec.get("has_tools"):
                    ex["tools"] = [
                        {"name": t.name, "description": t.description, "parameters": t.parameters}
                        for t in EXTENDED_TOOLS
                    ]
                by_domain.setdefault(dom, []).append(ex)
            except Exception:
                pass

    rft_examples: list[dict[str, Any]] = []
    for dom, items in by_domain.items():
        rng.shuffle(items)
        # Cap each domain at 2,500 examples for clean diversity
        rft_examples.extend(items[:2500])

    n_replay = max(200, int(len(rft_examples) * 0.25))  # ~20% of final mixture
    for txt in replay_texts[:n_replay]:
        rft_examples.append({"raw_text": txt})
    rng.shuffle(rft_examples)

    print(
        f"\n=== Phase 2.5: Online RFT Refresh ===\n"
        f"  Harvested domains: { {k: len(v) for k, v in sorted(by_domain.items())} }\n"
        f"  Total RFT + 20% replay examples: {len(rft_examples)}",
        flush=True,
    )

    if len(rft_examples) < 50:
        print("[RFT] Too few harvested traces (<50); passing checkpoint through unchanged.", flush=True)
        return checkpoint_dir

    ds = PackedSFTDataset(rft_examples, tokenizer, pack_length=seq_len)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        collate_fn=lambda b: collate_sft_batch(b, pad_id=tokenizer.pad_id),
    )
    model = load_checkpoint(checkpoint_dir, device=device)
    model.grad_checkpointing = grad_checkpointing
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    t0 = time.perf_counter()
    it = iter(loader)
    losses: list[float] = []

    for step in range(1, steps + 1):
        prog = (step - 1) / max(steps - 1, 1)
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        acc_loss = 0.0
        for _ in range(grad_accum):
            try:
                x, y = next(it)
            except StopIteration:
                it = iter(loader)
                x, y = next(it)
            x = x.to(device)
            y = y.to(device)
            with get_autocast_ctx(dtype_name, device):
                out = model(x, labels=y)
                loss = out.loss / grad_accum
            loss.backward()
            acc_loss += float(out.lm_loss.item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(acc_loss)
        if step == 1 or step % 25 == 0 or step == steps:
            print(
                f"  [RFT {step:3d}/{steps}] loss={acc_loss:.4f} | lr={cur_lr:.2e} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    ckpt_out = output_dir / "checkpoint_rft"
    save_checkpoint(model, ckpt_out, extra_meta={"rft_steps": steps, "rft_examples": len(rft_examples), "final_loss": round(losses[-1], 4)})
    (output_dir / "rft_summary.json").write_text(
        json.dumps({"steps": steps, "examples": len(rft_examples), "losses": losses, "wall_s": round(time.perf_counter() - t0, 1)}, indent=2),
        encoding="utf-8",
    )
    return ckpt_out


def main() -> None:
    parser = argparse.ArgumentParser(description="3-Phase Cloud RLVR + Online RFT Launcher.")
    parser.add_argument("--phase", type=str, default="all", choices=["r1", "r2", "rft", "r3", "all", "smoke"])
    parser.add_argument("--checkpoint-dir", type=str, required=True)
    parser.add_argument("--tokenizer-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="checkpoints/deepkedi_376m_rlvr_v2")
    parser.add_argument("--replay-json", type=str, default="data/sft_mix_376m_32k.json")
    parser.add_argument("--dtype", type=str, default="bf16")
    parser.add_argument("--verify-workers", type=int, default=8)
    parser.add_argument("--logprob-micro-batch", type=int, default=16)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--r1-steps", type=int, default=1000)
    parser.add_argument("--r2-steps", type=int, default=1400)
    parser.add_argument("--rft-steps", type=int, default=150)
    parser.add_argument("--rft-batch-size", type=int, default=1)
    parser.add_argument("--rft-grad-accum", type=int, default=16)
    parser.add_argument("--r3-steps", type=int, default=900)
    parser.add_argument("--r1-wall-min", type=float, default=225.0)
    parser.add_argument("--r2-wall-min", type=float, default=350.0)
    parser.add_argument("--r3-wall-min", type=float, default=215.0)
    parser.add_argument("--hf-sync-repo", type=str, default=None)
    parser.add_argument("--hf-sync-subdir", type=str, default="deepkedi_376m_rlvr_v2")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    configure_rocm_env(enable_experimental_sdpa=True)
    device = get_device()
    tok = DeepKediTokenizer.from_pretrained(args.tokenizer_dir)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    sync_cb = make_hf_sync_callback(args.hf_sync_repo, args.hf_sync_subdir)

    replay_p = Path(args.replay_json) if args.replay_json else None
    replay_texts = load_replay_texts(replay_p, n_max=2400, seed=args.seed)
    replay_blocks = build_replay_blocks(replay_texts, tok, seq_len=1024)
    print(f"[RLVR] Loaded {len(replay_texts)} replay docs -> {len(replay_blocks)} packed 1024-tok anchor blocks", flush=True)

    # Local 2-step smoke test mode ($0.00 verification on Radeon 890M!)
    if args.phase == "smoke":
        print("\n=== LOCAL 2-STEP RLVR SMOKE TEST ===", flush=True)
        model = load_checkpoint(args.checkpoint_dir, device=device)
        train_p = generate_rlvr_prompts(n_samples=60, seed=args.seed)
        eval_p = generate_rlvr_eval_suite(per_domain=1, seed=9999)
        cfg = RLVRConfig(
            steps=2,
            prompts_per_step=2,
            group_size=4,
            max_new_tokens=96,
            lr=5e-6,
            kl_coef=0.05,
            clip_low=0.20,
            clip_high=0.28,
            ppo_epochs=2,
            logprob_micro_batch=4,
            replay_nll_weight=0.05,
            replay_every=1,
            replay_seq_len=512,
            replay_batch_size=1,
            verify_workers=4,
            eval_every=0,
            save_every=0,
            grad_checkpointing=True,
            dtype=args.dtype,
            seed=args.seed,
        )
        small_replay = build_replay_blocks(replay_texts[:40], tok, seq_len=512)
        trainer = RLVRTrainer(model, tok, cfg, replay_blocks=small_replay)
        res = trainer.train(train_p, out_root / "smoke", eval_prompts=eval_p)
        print(
            f"\n[SMOKE DONE] rollouts={res['total_rollouts']} | harvested={res['total_harvested']} | "
            f"step1_kl={res['history'][0]['mean_kl']} | peak_vram={res['peak_vram_mb']} MB | "
            f"wall={res['wall_seconds']}s",
            flush=True,
        )
        return

    eval_suite = generate_rlvr_eval_suite(per_domain=10, seed=9999)
    cur_ckpt = Path(args.checkpoint_dir)
    harvest_paths: list[Path] = []

    if args.phase in {"r1", "all"}:
        p1_final = out_root / "phase1_r1" / "checkpoint_rlvr_final"
        if (p1_final / "model.safetensors").exists():
            print(f"\n=== PHASE 1 (R1) already complete at {p1_final}; skipping! ===", flush=True)
            cur_ckpt = p1_final
            if (out_root / "phase1_r1" / "rft_verified_traces.jsonl").exists():
                harvest_paths.append(out_root / "phase1_r1" / "rft_verified_traces.jsonl")
        else:
            p1_resume = out_root / "phase1_r1" / "checkpoint_rlvr_latest"
            init_p1 = p1_resume if (p1_resume / "model.safetensors").exists() else cur_ckpt
            print(f"\n=== PHASE 1 (R1): 10-Domain Broad RLVR @ 256 tok (init={init_p1}) ===", flush=True)
            model = load_checkpoint(init_p1, device=device)
            p1_prompts = generate_rlvr_prompts(n_samples=16000, seed=args.seed, weights=DOMAIN_WEIGHTS)
            cfg1 = RLVRConfig(
                steps=args.r1_steps,
                prompts_per_step=12,
                group_size=8,
                max_new_tokens=256,
                lr=6e-6,
                min_lr_ratio=0.30,
                kl_coef=0.05,
                clip_low=0.20,
                clip_high=0.28,
                ppo_epochs=2,
                logprob_micro_batch=args.logprob_micro_batch,
                replay_nll_weight=0.05,
                replay_every=4,
                verify_workers=args.verify_workers,
                eval_every=200,
                save_every=150,
                max_wall_minutes=args.r1_wall_min,
                grad_checkpointing=args.grad_checkpointing,
                dtype=args.dtype,
                seed=args.seed,
            )
            tr1 = RLVRTrainer(model, tok, cfg1, replay_blocks=replay_blocks, on_checkpoint=sync_cb)
            res1 = tr1.train(p1_prompts, out_root / "phase1_r1", eval_prompts=eval_suite)
            cur_ckpt = Path(res1["checkpoint_dir"])
            harvest_paths.append(Path(res1["harvest_file"]))
            del model, tr1
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if args.phase in {"r2", "all"}:
        p2_final = out_root / "phase2_r2" / "checkpoint_rlvr_final"
        if (p2_final / "model.safetensors").exists():
            print(f"\n=== PHASE 2 (R2) already complete at {p2_final}; skipping! ===", flush=True)
            cur_ckpt = p2_final
            if (out_root / "phase2_r2" / "rft_verified_traces.jsonl").exists():
                harvest_paths.append(out_root / "phase2_r2" / "rft_verified_traces.jsonl")
        else:
            p2_resume = out_root / "phase2_r2" / "checkpoint_rlvr_latest"
            init_p2 = p2_resume if (p2_resume / "model.safetensors").exists() else cur_ckpt
            print(f"\n=== PHASE 2 (R2): Harder-Weighted Long-Horizon RLVR @ 512 tok, G=12 (init={init_p2}) ===", flush=True)
            model = load_checkpoint(init_p2, device=device)
            p2_prompts = generate_rlvr_prompts(n_samples=20000, seed=args.seed + 100, weights=PHASE2_HARD_WEIGHTS)
            cfg2 = RLVRConfig(
                steps=args.r2_steps,
                prompts_per_step=8,
                group_size=12,
                max_new_tokens=512,
                lr=4e-6,
                min_lr_ratio=0.25,
                kl_coef=0.04,
                clip_low=0.20,
                clip_high=0.28,
                ppo_epochs=2,
                logprob_micro_batch=max(4, args.logprob_micro_batch // 2),
                replay_nll_weight=0.05,
                replay_every=4,
                verify_workers=args.verify_workers,
                eval_every=200,
                save_every=150,
                max_wall_minutes=args.r2_wall_min,
                grad_checkpointing=True,
                dtype=args.dtype,
                seed=args.seed + 100,
            )
            tr2 = RLVRTrainer(model, tok, cfg2, replay_blocks=replay_blocks, on_checkpoint=sync_cb)
            res2 = tr2.train(p2_prompts, out_root / "phase2_r2", eval_prompts=eval_suite)
            cur_ckpt = Path(res2["checkpoint_dir"])
            harvest_paths.append(Path(res2["harvest_file"]))
            del model, tr2
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if args.phase in {"rft", "all"}:
        rft_final = out_root / "phase2_5_rft" / "checkpoint_rft"
        if (rft_final / "model.safetensors").exists():
            print(f"\n=== PHASE 2.5 (RFT) already complete at {rft_final}; skipping! ===", flush=True)
            cur_ckpt = rft_final
        else:
            if not harvest_paths:
                for cand in (out_root / "phase1_r1" / "rft_verified_traces.jsonl", out_root / "phase2_r2" / "rft_verified_traces.jsonl"):
                    if cand.exists():
                        harvest_paths.append(cand)
            cur_ckpt = run_rft_refresh(
                cur_ckpt,
                tok,
                harvest_paths,
                replay_texts,
                out_root / "phase2_5_rft",
                steps=args.rft_steps,
                batch_size=args.rft_batch_size,
                grad_accum=args.rft_grad_accum,
                dtype_name=args.dtype,
                seed=args.seed + 200,
            )
            if sync_cb is not None:
                sync_cb(cur_ckpt, args.rft_steps, 0)
            if args.phase == "rft":
                from concurrent.futures import ProcessPoolExecutor
                from deepkedi.train.rlvr import evaluate_rlvr_suite
                print("\n=== Post-RFT 10-Domain RLVR Held-Out Eval (100 prompts) ===", flush=True)
                ev_model = load_checkpoint(cur_ckpt, device=device)
                with ProcessPoolExecutor(max_workers=min(args.verify_workers, 4)) as ex:
                    rft_ev = evaluate_rlvr_suite(
                        ev_model, tok, eval_suite, device,
                        dtype_name=args.dtype, max_new_tokens=256, batch_size=10, executor=ex,
                    )
                print(
                    f"[RFT Eval] reward={rft_ev['mean_reward']:.3f} | task={rft_ev['task_score']:.1%} | "
                    f"fmt={rft_ev['format_valid_rate']:.1%} | stop={rft_ev['stopped_rate']:.1%} | "
                    f"{rft_ev['per_domain_reward']}",
                    flush=True,
                )
                (out_root / "phase2_5_rft" / "rft_rlvr_eval.json").write_text(
                    json.dumps(rft_ev, indent=2), encoding="utf-8"
                )
                del ev_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if args.phase in {"r3", "all"}:
        p3_resume = out_root / "phase3_r3" / "checkpoint_rlvr_latest"
        init_p3 = p3_resume if (p3_resume / "model.safetensors").exists() else cur_ckpt
        print(f"\n=== PHASE 3 (R3): Final Tight-KL Precision RLVR @ 384 tok (init={init_p3}) ===", flush=True)
        model = load_checkpoint(init_p3, device=device)
        p3_prompts = generate_rlvr_prompts(n_samples=16000, seed=args.seed + 300, weights=DOMAIN_WEIGHTS)
        cfg3 = RLVRConfig(
            steps=args.r3_steps,
            prompts_per_step=10,
            group_size=10,
            max_new_tokens=384,
            lr=3e-6,
            min_lr_ratio=0.10,
            kl_coef=0.06,
            clip_low=0.20,
            clip_high=0.28,
            ppo_epochs=2,
            logprob_micro_batch=max(8, args.logprob_micro_batch // 2),
            replay_nll_weight=0.05,
            replay_every=4,
            verify_workers=args.verify_workers,
            eval_every=150,
            save_every=150,
            max_wall_minutes=args.r3_wall_min,
            grad_checkpointing=True,
            dtype=args.dtype,
            seed=args.seed + 300,
        )
        tr3 = RLVRTrainer(model, tok, cfg3, replay_blocks=replay_blocks, on_checkpoint=sync_cb)
        res3 = tr3.train(p3_prompts, out_root / "phase3_r3", eval_prompts=eval_suite)
        cur_ckpt = Path(res3["checkpoint_dir"])
        print(f"\n=== ALL RLVR PHASES COMPLETE! Final checkpoint: {cur_ckpt} ===", flush=True)


if __name__ == "__main__":
    main()
