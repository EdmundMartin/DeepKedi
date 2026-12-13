"""Pretraining loop for DeepKedi with exact FLOPs, tokens, wall-clock, & BPB telemetry."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import torch
from torch.utils.data import DataLoader

from deepkedi.config import TrainConfig
from deepkedi.data.datasets import MemmapLMDataset
from deepkedi.data.shards import ShardMetadata, loss_to_bpb
from deepkedi.models import DeepKediForCausalLM
from deepkedi.train.optimizer import build_lr_schedule, build_optimizer
from deepkedi.train.rocm_utils import (
    clear_gpu_memory,
    configure_rocm_env,
    get_autocast_ctx,
    get_device,
    peak_vram_mb,
    resolve_dtype,
    save_checkpoint,
    seed_everything,
)


@dataclass
class PretrainResult:
    run_name: str
    arch_family: str
    total_params: int
    non_embedding_params: int
    active_non_emb_params: int
    effective_depth: int
    kv_bytes_per_tok: int
    steps: int
    tokens_seen: int
    total_flops: float
    wall_seconds: float
    tokens_per_sec: float
    achieved_tflops: float
    peak_vram_mb: float
    final_train_loss: float
    final_val_loss: float
    final_val_bpb: float
    final_val_ppl: float
    best_val_loss: float
    history: list[dict[str, Any]]
    checkpoint_dir: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@torch.no_grad()
def eval_lm_loss(
    model: DeepKediForCausalLM,
    val_loader: DataLoader,
    device: torch.device,
    dtype_name: str = "bf16",
    max_batches: int = 20,
    num_loops: int | None = None,
) -> float:
    """Evaluate exact cross-entropy LM loss (excluding aux losses) on validation batches."""
    was_training = model.training
    model.eval()
    losses: list[float] = []
    for idx, (x, y) in enumerate(val_loader):
        if idx >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with get_autocast_ctx(dtype_name, device):
            out = model(x, labels=y, num_loops=num_loops)
        assert out.lm_loss is not None
        losses.append(float(out.lm_loss.item()))
    if was_training:
        model.train()
    return float(sum(losses) / max(len(losses), 1))


def run_pretrain(
    model: DeepKediForCausalLM,
    train_ds: MemmapLMDataset,
    val_ds: MemmapLMDataset,
    train_cfg: TrainConfig,
    shard_meta: ShardMetadata | None = None,
    max_flops: float | None = None,
    max_wall_seconds: float | None = None,
    save_final: bool = True,
    verbose: bool = True,
) -> PretrainResult:
    """Train a DeepKedi model on ROCm/CUDA/CPU with full scaling & efficiency telemetry.

    Supports stopping by:
      - ``train_cfg.max_steps`` (or ``train_cfg.max_tokens``)
      - ``max_flops`` (for exact iso-FLOP architecture comparisons!)
      - ``max_wall_seconds`` (for iso-wall-clock comparisons on local hardware!)
    """
    configure_rocm_env()
    seed_everything(train_cfg.seed)
    clear_gpu_memory()

    device = get_device()
    model = model.to(device)
    model.grad_checkpointing = train_cfg.grad_checkpointing

    param_stats = model.count_parameters()
    flops_per_tok = model.estimate_flops_per_token(train_cfg.seq_len)
    kv_bytes = model.kv_cache_bytes_per_token(bytes_per_elem=2)
    bpt = shard_meta.bytes_per_token if shard_meta is not None else 4.0

    # Derive effective max_steps from max_tokens / max_flops if provided
    toks_per_step = train_cfg.tokens_per_step
    max_steps = train_cfg.max_steps
    if train_cfg.max_tokens is not None:
        max_steps = max(1, train_cfg.max_tokens // toks_per_step)
    if max_flops is not None:
        flops_per_step = flops_per_tok * toks_per_step
        max_steps = max(1, int(round(max_flops / flops_per_step)))

    train_loader = DataLoader(
        train_ds,
        batch_size=train_cfg.micro_batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=train_cfg.micro_batch_size,
        shuffle=False,
        drop_last=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    optimizer = build_optimizer(
        model,
        optimizer_name=train_cfg.optimizer,
        lr=train_cfg.learning_rate,
        muon_lr=train_cfg.muon_lr,
        weight_decay=train_cfg.weight_decay,
        beta1=train_cfg.beta1,
        beta2=train_cfg.beta2,
    )
    base_lrs = [g["lr"] for g in optimizer.param_groups]
    lr_mult = build_lr_schedule(
        train_cfg.lr_schedule,
        max_steps=max_steps,
        warmup_steps=train_cfg.warmup_steps,
        min_lr_ratio=train_cfg.min_lr_ratio,
        wsd_decay_frac=train_cfg.wsd_decay_frac,
    )

    use_fp16_scaler = device.type == "cuda" and resolve_dtype(train_cfg.dtype, device) == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)

    out_dir = Path(train_cfg.output_dir) / train_cfg.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "metrics.jsonl"

    train_iter = iter(train_loader)
    history: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    last_train_loss = float("inf")
    last_val_loss = float("inf")
    tokens_seen = 0
    total_flops = 0.0

    # Initial eval (step 0)
    init_val = eval_lm_loss(model, val_loader, device, train_cfg.dtype, max_batches=train_cfg.eval_steps)
    best_val_loss = init_val
    last_val_loss = init_val
    history.append(
        {
            "step": 0,
            "tokens": 0,
            "flops": 0.0,
            "wall_s": 0.0,
            "val_loss": init_val,
            "val_bpb": loss_to_bpb(init_val, bpt),
        }
    )

    if verbose:
        print(
            f"[{train_cfg.run_name}] arch={model.cfg.arch_family} | "
            f"params={param_stats['total']/1e6:.2f}M (active_non_emb={param_stats['active_non_embedding_per_token']/1e6:.2f}M, "
            f"depth={param_stats['effective_depth']}) | steps={max_steps} ({max_steps * toks_per_step / 1e6:.2f}M tok) | "
            f"init_val={init_val:.4f}"
        )

    t_start = time.perf_counter()
    step_completed = 0
    model.train()

    for step in range(1, max_steps + 1):
        # Update LR across all optimizer groups
        m = lr_mult(step - 1)
        for g, blr in zip(optimizer.param_groups, base_lrs):
            g["lr"] = blr * m

        optimizer.zero_grad(set_to_none=True)
        step_lm_loss = 0.0
        step_aux_loss = 0.0

        for _ in range(train_cfg.grad_accum_steps):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y = next(train_iter)

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with get_autocast_ctx(train_cfg.dtype, device):
                out = model(x, labels=y)
                assert out.loss is not None and out.lm_loss is not None
                loss_scaled = out.loss / train_cfg.grad_accum_steps

            if use_fp16_scaler:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            step_lm_loss += float(out.lm_loss.item()) / train_cfg.grad_accum_steps
            if out.aux_loss is not None:
                step_aux_loss += float(out.aux_loss.item()) / train_cfg.grad_accum_steps

        if use_fp16_scaler:
            scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip).item())
        if use_fp16_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        step_completed = step
        tokens_seen += toks_per_step
        total_flops += flops_per_tok * toks_per_step
        last_train_loss = step_lm_loss

        elapsed = time.perf_counter() - t_start
        should_eval = (step % train_cfg.eval_interval == 0) or (step == max_steps)
        if max_wall_seconds is not None and elapsed >= max_wall_seconds:
            should_eval = True

        if should_eval or (step % train_cfg.log_interval == 0):
            rec: dict[str, Any] = {
                "step": step,
                "tokens": tokens_seen,
                "flops": total_flops,
                "wall_s": round(elapsed, 2),
                "tok_per_s": round(tokens_seen / max(elapsed, 1e-6), 1),
                "train_loss": round(step_lm_loss, 4),
                "aux_loss": round(step_aux_loss, 5),
                "grad_norm": round(grad_norm, 3),
                "lr": round(optimizer.param_groups[0]["lr"], 6),
            }
            if should_eval:
                val_loss = eval_lm_loss(
                    model, val_loader, device, train_cfg.dtype, max_batches=train_cfg.eval_steps
                )
                last_val_loss = val_loss
                best_val_loss = min(best_val_loss, val_loss)
                rec["val_loss"] = round(val_loss, 4)
                rec["val_bpb"] = round(loss_to_bpb(val_loss, bpt), 4)
                rec["val_ppl"] = round(math.exp(min(val_loss, 20.0)), 2)

            history.append(rec)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

            if verbose and (should_eval or step % max(train_cfg.log_interval * 5, 1) == 0):
                val_str = f" | val={rec['val_loss']:.4f} (bpb={rec['val_bpb']:.3f})" if "val_loss" in rec else ""
                print(
                    f"  step {step:4d}/{max_steps} | tok={tokens_seen/1e6:.2f}M | "
                    f"train={step_lm_loss:.4f}{val_str} | {rec['tok_per_s']:.0f} tok/s | {elapsed:.1f}s"
                )

        if max_wall_seconds is not None and elapsed >= max_wall_seconds:
            break

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t_start
    tok_s = tokens_seen / max(wall_s, 1e-6)
    tflops = (total_flops / max(wall_s, 1e-6)) / 1e12
    vram_mb = peak_vram_mb()

    ckpt_path: str | None = None
    if save_final:
        ckpt_dir = save_checkpoint(model, out_dir / "checkpoint_final")
        ckpt_path = str(ckpt_dir)

    result = PretrainResult(
        run_name=train_cfg.run_name,
        arch_family=model.cfg.arch_family,
        total_params=param_stats["total"],
        non_embedding_params=param_stats["non_embedding"],
        active_non_emb_params=param_stats["active_non_embedding_per_token"],
        effective_depth=param_stats["effective_depth"],
        kv_bytes_per_tok=kv_bytes,
        steps=step_completed,
        tokens_seen=tokens_seen,
        total_flops=total_flops,
        wall_seconds=round(wall_s, 2),
        tokens_per_sec=round(tok_s, 1),
        achieved_tflops=round(tflops, 3),
        peak_vram_mb=round(vram_mb, 1),
        final_train_loss=round(last_train_loss, 4),
        final_val_loss=round(last_val_loss, 4),
        final_val_bpb=round(loss_to_bpb(last_val_loss, bpt), 4),
        final_val_ppl=round(math.exp(min(last_val_loss, 20.0)), 2),
        best_val_loss=round(best_val_loss, 4),
        history=history,
        checkpoint_dir=ckpt_path,
    )
    (out_dir / "summary.json").write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return result
