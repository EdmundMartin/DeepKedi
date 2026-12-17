"""Production RunPod Trainer for DeepKedi-v1 (Single-GPU & Multi-GPU DDP via torchrun).

Features built for a $20 RunPod training run:
  - Flagship presets: DeepKedi-1B-A215M-MLA-MoE, DeepKedi-1B-A240M-Flash, DeepKedi-500M-Loop-MLA-MoE, etc.
  - Multi-shard memmap data loading (handles 6B-10B+ tokens cleanly with zero RAM blowup).
  - Independent 4-domain validation logging: General, Science, Code, Math (loss & BPB).
  - ``torch.compile`` + BF16 + TF32 + Muon/AdamW + WSD (Warmup-Stable-Decay) LR schedule.
  - Seamless Stage 1 (Pretrain) -> Stage 2 (Anneal) -> Stage 3 (Real Multi-Domain SFT + GRPO RL).
  - Automatic checkpoint saving & ``--resume`` (protects against RunPod spot/community interruptions).
  - Hard ``--max-hours`` cost guard so your pod never overspends your $20 budget.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import time
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from deepkedi.data.datamix import load_real_sft_mixture
from deepkedi.data.datasets import MemmapLMDataset, ShardedMemmapDataset
from deepkedi.data.shards import loss_to_bpb
from deepkedi.data.synthetic_tasks import generate_grpo_math_tool_prompts
from deepkedi.models import (
    FLAGSHIP_PRESETS,
    DeepKediForCausalLM,
    build_flagship_config,
)
from deepkedi.tokenizer import DeepKediTokenizer
from deepkedi.train.grpo import GRPOConfig, GRPOTrainer
from deepkedi.train.optimizer import build_lr_schedule, build_optimizer
from deepkedi.train.pretrain import eval_lm_loss
from deepkedi.train.rocm_utils import (
    configure_rocm_env,
    get_autocast_ctx,
    load_checkpoint,
    peak_vram_mb,
    save_checkpoint,
    seed_everything,
)
from deepkedi.train.sft import run_sft


def _init_dist() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        return rank, local_rank, world_size, device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 0, 1, device


def _eval_all_domains(
    model: DeepKediForCausalLM,
    val_loaders: dict[str, tuple[DataLoader, float]],
    device: torch.device,
    dtype_name: str,
    max_batches: int = 20,
) -> dict[str, dict[str, float]]:
    results: dict[str, dict[str, float]] = {}
    losses: list[float] = []
    bpbs: list[float] = []
    for dom, (loader, bpt) in val_loaders.items():
        l_val = eval_lm_loss(model, loader, device, dtype_name=dtype_name, max_batches=max_batches)
        b_val = loss_to_bpb(l_val, bpt)
        results[dom] = {"loss": round(l_val, 4), "bpb": round(b_val, 4)}
        losses.append(l_val)
        bpbs.append(b_val)
    if losses:
        results["mean"] = {
            "loss": round(sum(losses) / len(losses), 4),
            "bpb": round(sum(bpbs) / len(bpbs), 4),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="DeepKedi-v1 RunPod Production Trainer")
    parser.add_argument("--preset", type=str, default="deepkedi-216m-a98m-mla-moe", choices=FLAGSHIP_PRESETS)
    parser.add_argument("--smoke-tiny", action="store_true", help="Use tiny nano-scale MLA-MoE config for fast local pipeline verification.")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory with mix_meta.json and train_XXX.bin shards.")
    parser.add_argument("--tokenizer-dir", type=str, default=None, help="Tokenizer directory (optional override; avoids needing --data-dir in sft_rl).")
    parser.add_argument("--output-dir", type=str, default="runs/deepkedi_216m")
    parser.add_argument("--init-from", type=str, default=None, help="Initialize weights from checkpoint dir (e.g., Stage 1 -> Stage 2 annealing).")
    parser.add_argument("--resume", action="store_true", help="Resume latest step/optimizer state from output-dir/latest.")
    parser.add_argument("--stage", type=str, default="pretrain", choices=["pretrain", "anneal", "sft_rl"])

    # Sequence & batch sizing (default global batch = 524,288 tokens @ seq_len=2048)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--micro-batch", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=9_600_000_000)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-hours", type=float, default=None, help="Hard wall-clock budget guard in hours.")

    # Optimizer & schedule
    parser.add_argument("--optimizer", type=str, default="muon_adamw", choices=["adamw", "muon_adamw"])
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--muon-lr", type=float, default=1.5e-3)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--schedule", type=str, default="wsd", choices=["wsd", "cosine"])
    parser.add_argument("--warmup-steps", type=int, default=150)
    parser.add_argument("--wsd-decay-frac", type=float, default=0.15)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile (recommended on H100/B200/5090).")
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument(
        "--rope-scaling",
        type=str,
        default="none",
        choices=["none", "linear", "ntk", "yarn"],
        help="Optional RoPE context-extension scaling (use 'yarn' when extending seq_len beyond base ctx).",
    )
    parser.add_argument("--rope-scaling-factor", type=float, default=None, help="Override scaling factor (default seq_len / orig_ctx).")
    parser.add_argument("--rope-orig-max-seq-len", type=int, default=None, help="Original pretraining context length for YaRN.")

    # Logging & checkpointing
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-steps", type=int, default=20)
    parser.add_argument("--save-interval", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)

    # Stage 3 SFT + GRPO counts
    parser.add_argument("--sft-smoltalk", type=int, default=20000)
    parser.add_argument("--sft-tulu3", type=int, default=12000)
    parser.add_argument("--sft-code", type=int, default=10000)
    parser.add_argument("--sft-tools", type=int, default=4000)
    parser.add_argument("--sft-epochs", type=int, default=2)
    parser.add_argument("--grpo-steps", type=int, default=60)
    args = parser.parse_args()

    configure_rocm_env(enable_experimental_sdpa=True)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    rank, local_rank, world_size, device = _init_dist()
    is_master = rank == 0
    seed_everything(args.seed + rank)

    data_dir = Path(args.data_dir) if args.data_dir else None
    out_dir = Path(args.output_dir)
    if is_master:
        out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((data_dir / "mix_meta.json").read_text(encoding="utf-8")) if data_dir else {}
    if args.tokenizer_dir:
        tok_dir = Path(args.tokenizer_dir)
    elif data_dir is not None and (data_dir / "tokenizer" / "tokenizer.json").exists():
        tok_dir = data_dir / "tokenizer"
    else:
        raw_tok = meta.get("tokenizer_dir")
        assert raw_tok is not None, "Provide --data-dir (with mix_meta.json) or --tokenizer-dir"
        tok_dir = (data_dir / raw_tok) if (data_dir is not None and not Path(raw_tok).is_absolute() and (data_dir / raw_tok).exists()) else Path(raw_tok)
    tok = DeepKediTokenizer.from_pretrained(tok_dir)

    # Stage 3: Real Multi-Domain SFT + GRPO RL (single-GPU master path)
    if args.stage == "sft_rl":
        if not is_master:
            return
        assert args.init_from is not None, "--init-from checkpoint required for --stage sft_rl"
        model = load_checkpoint(args.init_from, device=device)
        if args.rope_scaling != "none":
            model.configure_rope_scaling(
                max_seq_len=max(model.cfg.max_seq_len, args.seq_len),
                scaling_type=args.rope_scaling,
                scaling_factor=args.rope_scaling_factor,
                original_max_seq_len=args.rope_orig_max_seq_len,
            )
        else:
            model.cfg.max_seq_len = max(model.cfg.max_seq_len, args.seq_len)
        model.grad_checkpointing = args.grad_checkpointing

        print("[RunPod Stage 3] Streaming real multi-domain SFT mixture (SmolTalk + Tulu-3 + OpenCodeInstruct + Hermes Tools)...")
        sft_examples = load_real_sft_mixture(
            n_smoltalk=args.sft_smoltalk,
            n_tulu3=args.sft_tulu3,
            n_code=args.sft_code,
            n_tools=args.sft_tools,
            seed=args.seed,
        )
        print(f"[RunPod Stage 3] Loaded {len(sft_examples):,} multi-domain SFT conversations.")
        run_sft(
            model,
            tok,
            sft_examples,
            output_dir=out_dir / "sft",
            epochs=args.sft_epochs,
            batch_size=args.micro_batch,
            grad_accum_steps=args.grad_accum,
            lr=args.lr,
            max_length=min(args.seq_len, 2048),
            dtype_name=args.dtype,
            verbose=True,
        )
        print("[RunPod Stage 3] Running GRPO RL on verifiable math & tool-use prompts...")
        rl_prompts = generate_grpo_math_tool_prompts(n_samples=256, seed=args.seed)
        grpo_cfg = GRPOConfig(
            steps=args.grpo_steps,
            prompts_per_step=4,
            group_size=4,
            max_new_tokens=128,
            lr=2e-5,
            kl_coef=0.04,
            dtype=args.dtype,
        )
        GRPOTrainer(model, tok, grpo_cfg).train(rl_prompts, output_dir=out_dir / "grpo", verbose=True)
        return

    # Build or load model for Stage 1 (Pretrain) / Stage 2 (Anneal)
    resume_state_path = out_dir / "latest" / "trainer_state.pt"
    if args.resume and resume_state_path.exists():
        if is_master:
            print(f"[RunPod] Resuming checkpoint from {out_dir / 'latest'}...")
        raw_model = load_checkpoint(out_dir / "latest", device=device)
    elif args.init_from is not None:
        if is_master:
            print(f"[RunPod] Initializing model weights from {args.init_from} (stage={args.stage})...")
        raw_model = load_checkpoint(args.init_from, device=device)
        if args.rope_scaling != "none":
            raw_model.configure_rope_scaling(
                max_seq_len=max(raw_model.cfg.max_seq_len, args.seq_len),
                scaling_type=args.rope_scaling,
                scaling_factor=args.rope_scaling_factor,
                original_max_seq_len=args.rope_orig_max_seq_len,
            )
            if is_master:
                print(
                    f"[RunPod] Enabled RoPE scaling='{args.rope_scaling}' "
                    f"(factor={raw_model.cfg.attention.rope_scaling_factor:.2f}, "
                    f"orig_ctx={raw_model.cfg.attention.rope_original_max_seq_len} -> {raw_model.cfg.max_seq_len})"
                )
        else:
            raw_model.cfg.max_seq_len = max(raw_model.cfg.max_seq_len, args.seq_len)
    else:
        if args.smoke_tiny:
            from deepkedi.models import build_arch_config
            cfg = build_arch_config("moe", scale="tiny", vocab_size=tok.vocab_size, max_seq_len=args.seq_len)
            cfg.attention.attn_type = "mla"
        else:
            cfg = build_flagship_config(args.preset, vocab_size=tok.vocab_size, max_seq_len=args.seq_len)
        raw_model = DeepKediForCausalLM(cfg).to(device)

    raw_model.grad_checkpointing = args.grad_checkpointing
    param_stats = raw_model.count_parameters()
    flops_per_tok = raw_model.estimate_flops_per_token(args.seq_len)

    # Datasets & per-domain validation loaders
    shard_paths = [data_dir / f for f in meta["train_shards"]]
    train_ds = ShardedMemmapDataset(shard_paths, seq_len=args.seq_len, dtype=meta["dtype"])
    sampler = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed)
        if world_size > 1
        else None
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.micro_batch,
        shuffle=(sampler is None),
        sampler=sampler,
        drop_last=True,
        num_workers=2 if os.name != "nt" else 0,
        pin_memory=(device.type == "cuda"),
    )

    val_loaders: dict[str, tuple[DataLoader, float]] = {}
    val_bsz = min(args.micro_batch, 8)
    if is_master:
        for dom, info in meta.get("val_domains", {}).items():
            vds = MemmapLMDataset(data_dir / info["path"], seq_len=args.seq_len, dtype=meta["dtype"])
            vloader = DataLoader(vds, batch_size=val_bsz, shuffle=False, drop_last=True)
            val_loaders[dom] = (vloader, float(info["bytes_per_token"]))

    # Optional compile & DDP wrap
    model: torch.nn.Module = raw_model
    if args.compile and hasattr(torch, "compile"):
        if is_master:
            print("[RunPod] Compiling model with torch.compile...")
        model = torch.compile(model)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)

    tokens_per_step = args.micro_batch * args.grad_accum * args.seq_len * world_size
    max_steps = args.max_steps if args.max_steps is not None else max(1, args.max_tokens // tokens_per_step)

    optimizer = build_optimizer(
        raw_model,
        optimizer_name=args.optimizer,
        lr=args.lr,
        muon_lr=args.muon_lr,
        weight_decay=args.weight_decay,
    )
    base_lrs = [g["lr"] for g in optimizer.param_groups]

    # For Stage 2 annealing, decay linearly from peak LR down to min_lr_ratio over 100% of steps
    decay_frac = 1.0 if args.stage == "anneal" else args.wsd_decay_frac
    warmup = 20 if args.stage == "anneal" else args.warmup_steps
    lr_mult = build_lr_schedule(
        args.schedule,
        max_steps=max_steps,
        warmup_steps=warmup,
        min_lr_ratio=args.min_lr_ratio,
        wsd_decay_frac=decay_frac,
    )

    start_step = 0
    tokens_seen = 0
    if args.resume and resume_state_path.exists():
        st = torch.load(resume_state_path, map_location="cpu", weights_only=False)
        try:
            optimizer.load_state_dict(st["optimizer"])
        except ValueError as exc:
            if is_master:
                print(f"[RunPod] Optimizer group layout changed ({exc}); resuming weights + step with fresh optimizer state.")
        start_step = int(st["step"])
        tokens_seen = int(st["tokens_seen"])
        if is_master:
            print(f"[RunPod] Restored checkpoint at step={start_step}, tokens_seen={tokens_seen:,}")

    if is_master:
        print(
            f"[RunPod {args.stage.upper()}] {raw_model.cfg.name} | "
            f"total={param_stats['total']/1e6:.1f}M | active={param_stats['active_total_per_token']/1e6:.1f}M | "
            f"world={world_size} | tok/step={tokens_per_step:,} | steps={max_steps:,} ({max_steps*tokens_per_step/1e9:.2f}B tok)"
        )

    log_path = out_dir / f"metrics_{args.stage}.jsonl"
    t_start = time.perf_counter()
    t_window = t_start
    toks_window = 0
    epoch = 0
    train_iter = iter(train_loader)
    model.train()

    stop_requested = False

    def _handle_sigint(signum, frame):
        nonlocal stop_requested
        stop_requested = True
        if is_master:
            print("[RunPod] Received stop signal (SIGINT/SIGTERM); finishing current step and saving checkpoint...", flush=True)

    signal.signal(signal.SIGINT, _handle_sigint)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sigint)

    for step in range(start_step + 1, max_steps + 1):
        m = lr_mult(step - 1)
        for g, blr in zip(optimizer.param_groups, base_lrs):
            g["lr"] = blr * m

        optimizer.zero_grad(set_to_none=True)
        step_loss_t = torch.zeros((), device=device, dtype=torch.float32)

        aborted_step = False
        for micro in range(args.grad_accum):
            try:
                x, y = next(train_iter)
            except StopIteration:
                epoch += 1
                if sampler is not None:
                    sampler.set_epoch(epoch)
                train_iter = iter(train_loader)
                x, y = next(train_iter)
            except RuntimeError as exc:
                if stop_requested and "DataLoader worker" in str(exc):
                    aborted_step = True
                    break
                raise

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            # Avoid unnecessary DDP all-reduce on intermediate grad_accum micro-steps
            sync_ctx = model.no_sync() if (world_size > 1 and micro < args.grad_accum - 1) else torch.enable_grad()
            with sync_ctx:
                with get_autocast_ctx(args.dtype, device):
                    out = model(x, labels=y)
                    loss_scaled = out.loss / args.grad_accum
                loss_scaled.backward()
            step_loss_t = step_loss_t + out.lm_loss.detach().float()

        if aborted_step:
            optimizer.zero_grad(set_to_none=True)
            last_step = step - 1
            if is_master and last_step > start_step:
                ckpt = save_checkpoint(raw_model, out_dir / "latest", extra_meta={"step": last_step, "tokens": tokens_seen})
                torch.save({"step": last_step, "tokens_seen": tokens_seen, "optimizer": optimizer.state_dict()}, ckpt / "trainer_state.pt")
                print(f"[RunPod] Saved latest checkpoint at step {last_step} ({tokens_seen/1e9:.3f}B tok) after SIGTERM.", flush=True)
            break

        grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0).item())
        optimizer.step()
        step_loss = float((step_loss_t / args.grad_accum).item())
        tokens_seen += tokens_per_step
        toks_window += tokens_per_step

        elapsed = time.perf_counter() - t_start
        budget_hit = (args.max_hours is not None and (elapsed / 3600.0) >= args.max_hours) or stop_requested
        is_last = (step == max_steps) or budget_hit

        if is_master and (step % args.log_interval == 0 or step % args.eval_interval == 0 or is_last):
            now = time.perf_counter()
            tok_s = toks_window / max(now - t_window, 1e-6)
            t_window = now
            toks_window = 0
            tflops = (flops_per_tok * tok_s) / 1e12
            rec: dict[str, Any] = {
                "step": step,
                "tokens": tokens_seen,
                "wall_h": round(elapsed / 3600.0, 3),
                "tok_per_s": round(tok_s, 1),
                "tflops": round(tflops, 2),
                "train_loss": round(step_loss, 4),
                "grad_norm": round(grad_norm, 3),
                "lr": round(optimizer.param_groups[0]["lr"], 6),
                "vram_mb": round(peak_vram_mb(), 0),
            }
            if step % args.eval_interval == 0 or is_last:
                val_res = _eval_all_domains(raw_model, val_loaders, device, args.dtype, max_batches=args.eval_steps)
                rec["val"] = val_res
                dom_str = " | ".join(
                    f"{d}={v['loss']:.3f}({v['bpb']:.2f})" for d, v in val_res.items() if d != "mean"
                )
                print(
                    f"step {step:5d}/{max_steps} | tok={tokens_seen/1e9:.3f}B | "
                    f"train={step_loss:.4f} | {dom_str} | {tok_s:,.0f} tok/s ({tflops:.1f} TF/s) | {elapsed/60:.1f}m"
                )
            else:
                print(
                    f"step {step:5d}/{max_steps} | tok={tokens_seen/1e9:.3f}B | "
                    f"train={step_loss:.4f} | {tok_s:,.0f} tok/s ({tflops:.1f} TF/s)"
                )
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

        if is_master and (step % args.save_interval == 0 or is_last):
            ckpt = save_checkpoint(raw_model, out_dir / "latest", extra_meta={"step": step, "tokens": tokens_seen})
            torch.save({"step": step, "tokens_seen": tokens_seen, "optimizer": optimizer.state_dict()}, ckpt / "trainer_state.pt")
            if step == max_steps:
                # Only write *_final when the full target step count actually completes
                # (used by cloud.py watch / bootstrap.sh to distinguish finished vs time-limited runs!)
                save_checkpoint(raw_model, out_dir / f"checkpoint_{args.stage}_final", extra_meta={"step": step, "tokens": tokens_seen})

        if budget_hit:
            if is_master:
                reason = "SIGINT/SIGTERM" if stop_requested else f"--max-hours={args.max_hours}"
                print(f"[RunPod] Stopping cleanly due to {reason}; saved latest checkpoint for seamless --resume.")
            break

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
