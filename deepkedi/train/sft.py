"""Supervised Fine-Tuning (SFT) on System + Thinking + Tool-Call multi-turn conversations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import partial
import json
from pathlib import Path
import signal
import time
from typing import Any

import torch
from torch.utils.data import DataLoader

from deepkedi.data.datasets import PackedSFTDataset, SFTConversationDataset, collate_sft_batch
from deepkedi.models import DeepKediForCausalLM
from deepkedi.tokenizer import DeepKediTokenizer
from deepkedi.train.optimizer import build_lr_schedule, build_optimizer
from deepkedi.train.rocm_utils import (
    get_autocast_ctx,
    get_device,
    peak_vram_mb,
    save_checkpoint,
    seed_everything,
)


@dataclass
class SFTResult:
    epochs: int
    steps: int
    initial_loss: float
    final_loss: float
    wall_seconds: float
    history: list[dict[str, Any]]
    final_val_loss: float | None = None
    checkpoint_dir: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@torch.no_grad()
def _eval_sft_loss(
    model: DeepKediForCausalLM,
    loader: DataLoader,
    device: torch.device,
    dtype_name: str,
    max_batches: int = 32,
) -> float:
    was_training = model.training
    model.eval()
    losses: list[float] = []
    for idx, (input_ids, labels) in enumerate(loader):
        if idx >= max_batches:
            break
        input_ids = input_ids.to(device)
        labels = labels.to(device)
        with get_autocast_ctx(dtype_name, device):
            out = model(input_ids, labels=labels)
            if out.lm_loss is not None and torch.isfinite(out.lm_loss):
                losses.append(float(out.lm_loss.item()))
    if was_training:
        model.train()
    return sum(losses) / max(len(losses), 1) if losses else float("nan")


def run_sft(
    model: DeepKediForCausalLM,
    tokenizer: DeepKediTokenizer,
    train_examples: list[dict[str, Any]],
    output_dir: str | Path,
    epochs: int = 3,
    batch_size: int = 8,
    grad_accum_steps: int = 2,
    lr: float = 2e-4,
    min_lr_ratio: float = 0.05,
    max_length: int = 384,
    dtype_name: str = "bf16",
    train_on_thinking: bool = True,
    pack: bool = False,
    val_examples: list[dict[str, Any]] | None = None,
    save_every_steps: int = 0,
    eval_every_steps: int = 50,
    log_every_steps: int = 10,
    resume: bool = False,
    seed: int = 42,
    save_final: bool = True,
    verbose: bool = True,
) -> SFTResult:
    """Fine-tune a DeepKedi model with exact assistant-only loss masking, optional packing, & resume."""
    seed_everything(seed)
    device = get_device()
    model = model.to(device)
    model.train()

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    collate_fn = partial(collate_sft_batch, pad_id=tokenizer.pad_id)

    if pack:
        ds: Any = PackedSFTDataset(
            train_examples,
            tokenizer=tokenizer,
            pack_length=max_length,
            train_on_thinking=train_on_thinking,
        )
        if verbose:
            print(
                f"  [SFT] Packed {ds.num_conversations:,} conversations -> {len(ds):,} dense blocks "
                f"(len={max_length}, {ds.num_supervised_tokens:,} supervised assistant tokens)",
                flush=True,
            )
    else:
        ds = SFTConversationDataset(
            train_examples,
            tokenizer=tokenizer,
            max_length=max_length,
            train_on_thinking=train_on_thinking,
        )

    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)

    val_loader: DataLoader | None = None
    if val_examples:
        val_ds = SFTConversationDataset(
            val_examples,
            tokenizer=tokenizer,
            max_length=max_length,
            train_on_thinking=train_on_thinking,
        )
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    steps_per_epoch = max(1, (len(loader) + grad_accum_steps - 1) // max(grad_accum_steps, 1))
    total_steps = max(1, steps_per_epoch * epochs)
    optimizer = build_optimizer(model, optimizer_name="adamw", lr=lr, weight_decay=0.01)
    lr_mult = build_lr_schedule(
        "cosine",
        max_steps=total_steps,
        warmup_steps=max(2, total_steps // 20),
        min_lr_ratio=min_lr_ratio,
    )
    base_lrs = [g["lr"] for g in optimizer.param_groups]

    history: list[dict[str, Any]] = []
    opt_step = 0
    start_epoch = 1
    skip_steps_in_epoch = 0
    initial_loss: float | None = None
    final_loss = float("inf")
    final_val_loss: float | None = None
    tokens_seen = 0

    latest_dir = out_path / "latest"
    state_path = latest_dir / "trainer_state.pt"
    if resume and state_path.exists():
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        try:
            optimizer.load_state_dict(st["optimizer"])
        except ValueError:
            pass
        opt_step = int(st.get("opt_step", 0))
        start_epoch = int(st.get("epoch", 1))
        skip_steps_in_epoch = int(st.get("epoch_opt_step", 0))
        tokens_seen = int(st.get("tokens_seen", 0))
        history = list(st.get("history", []))
        if history:
            initial_loss = float(history[0]["loss"])
            final_loss = float(history[-1]["loss"])
        if verbose:
            print(
                f"  [SFT] Resumed from {latest_dir}: step={opt_step}/{total_steps}, "
                f"epoch={start_epoch}/{epochs}, tokens_seen={tokens_seen:,}",
                flush=True,
            )

    interrupted = False
    prev_handler = signal.getsignal(signal.SIGINT)

    def _on_sigint(_signum, _frame) -> None:
        nonlocal interrupted
        interrupted = True
        if verbose:
            print("\n  [SFT] Caught SIGINT — finishing current step and saving checkpoint...", flush=True)

    signal.signal(signal.SIGINT, _on_sigint)

    def _save_latest(ep_idx: int, ep_step: int) -> None:
        save_checkpoint(model, latest_dir, extra_meta={"opt_step": opt_step, "epoch": ep_idx, "tokens": tokens_seen})
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "opt_step": opt_step,
                "epoch": ep_idx,
                "epoch_opt_step": ep_step,
                "tokens_seen": tokens_seen,
                "history": history,
            },
            state_path,
        )

    t0 = time.perf_counter()
    step_t0 = t0
    step_toks = 0
    metrics_path = out_path / "metrics_sft.jsonl"

    if val_loader is not None and opt_step == 0:
        v0 = _eval_sft_loss(model, val_loader, device, dtype_name)
        final_val_loss = v0
        if verbose:
            print(f"  [SFT] Baseline val_loss (step 0): {v0:.4f}", flush=True)

    try:
        for ep in range(start_epoch, epochs + 1):
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            accum_cnt = 0
            ep_opt_step = 0
            skip_batches = (skip_steps_in_epoch * grad_accum_steps) if ep == start_epoch else 0

            for batch_idx, (input_ids, labels) in enumerate(loader, start=1):
                if batch_idx <= skip_batches:
                    if batch_idx % grad_accum_steps == 0:
                        ep_opt_step += 1
                    continue

                input_ids = input_ids.to(device)
                labels = labels.to(device)
                n_tok = int(input_ids.numel())
                tokens_seen += n_tok
                step_toks += n_tok

                with get_autocast_ctx(dtype_name, device):
                    out = model(input_ids, labels=labels)
                    assert out.loss is not None and out.lm_loss is not None
                    loss_scaled = out.loss / grad_accum_steps
                loss_scaled.backward()
                accum_loss += float(out.lm_loss.item())
                accum_cnt += 1

                if batch_idx % grad_accum_steps == 0 or batch_idx == len(loader):
                    m = lr_mult(opt_step)
                    for g, blr in zip(optimizer.param_groups, base_lrs):
                        g["lr"] = blr * m
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    opt_step += 1
                    ep_opt_step += 1

                    avg_l = accum_loss / max(accum_cnt, 1)
                    if initial_loss is None:
                        initial_loss = avg_l
                    final_loss = avg_l
                    accum_loss = 0.0
                    accum_cnt = 0

                    do_val = (
                        val_loader is not None
                        and eval_every_steps > 0
                        and (opt_step % eval_every_steps == 0 or opt_step == total_steps)
                    )
                    val_l: float | None = None
                    if do_val and val_loader is not None:
                        val_l = _eval_sft_loss(model, val_loader, device, dtype_name)
                        final_val_loss = val_l

                    if opt_step == 1 or opt_step % log_every_steps == 0 or opt_step == total_steps or do_val:
                        now = time.perf_counter()
                        dt = max(now - step_t0, 1e-6)
                        tok_s = step_toks / dt
                        step_t0 = now
                        step_toks = 0
                        elapsed_m = (now - t0) / 60.0
                        rem_steps = max(total_steps - opt_step, 0)
                        steps_done_run = max(opt_step - (skip_steps_in_epoch if ep == start_epoch else 0), 1)
                        eta_m = ((now - t0) / steps_done_run) * rem_steps / 60.0
                        cur_lr = optimizer.param_groups[0]["lr"]
                        rec: dict[str, Any] = {
                            "epoch": ep,
                            "step": opt_step,
                            "tokens": tokens_seen,
                            "loss": round(final_loss, 4),
                            "lr": round(cur_lr, 7),
                            "tok_per_s": round(tok_s, 1),
                            "vram_mb": round(peak_vram_mb(), 1),
                        }
                        if val_l is not None:
                            rec["val_loss"] = round(val_l, 4)
                        history.append(rec)
                        with metrics_path.open("a", encoding="utf-8") as mf:
                            mf.write(json.dumps(rec) + "\n")
                        if verbose:
                            v_str = f" | val={val_l:.4f}" if val_l is not None else ""
                            print(
                                f"  [SFT] ep {ep}/{epochs} step {opt_step:4d}/{total_steps} | "
                                f"loss={final_loss:.4f}{v_str} | lr={cur_lr:.2e} | "
                                f"{tok_s:,.0f} tok/s | {elapsed_m:.1f}m (ETA {eta_m:.1f}m)",
                                flush=True,
                            )

                    if save_every_steps > 0 and opt_step % save_every_steps == 0:
                        _save_latest(ep, ep_opt_step)
                        if verbose:
                            print(f"  [SFT] Saved checkpoint -> {latest_dir} (step {opt_step})", flush=True)

                    if interrupted:
                        _save_latest(ep, ep_opt_step)
                        break

            skip_steps_in_epoch = 0
            if interrupted:
                break
    finally:
        signal.signal(signal.SIGINT, prev_handler)

    wall_s = time.perf_counter() - t0
    ckpt_dir: str | None = None
    if save_final and not interrupted:
        ckpt_dir = str(save_checkpoint(model, out_path / "checkpoint_sft", extra_meta={"opt_step": opt_step, "tokens": tokens_seen}))

    res = SFTResult(
        epochs=epochs,
        steps=opt_step,
        initial_loss=round(initial_loss or final_loss, 4),
        final_loss=round(final_loss, 4),
        wall_seconds=round(wall_s, 2),
        history=history,
        final_val_loss=round(final_val_loss, 4) if final_val_loss is not None else None,
        checkpoint_dir=ckpt_dir,
    )
    (out_path / "sft_summary.json").write_text(json.dumps(res.to_dict(), indent=2), encoding="utf-8")
    return res
