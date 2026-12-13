"""Supervised Fine-Tuning (SFT) on System + Thinking + Tool-Call multi-turn conversations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import partial
import json
from pathlib import Path
import time
from typing import Any

import torch
from torch.utils.data import DataLoader

from deepkedi.data.datasets import SFTConversationDataset, collate_sft_batch
from deepkedi.models import DeepKediForCausalLM
from deepkedi.tokenizer import DeepKediTokenizer
from deepkedi.train.optimizer import build_lr_schedule, build_optimizer
from deepkedi.train.rocm_utils import (
    get_autocast_ctx,
    get_device,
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
    checkpoint_dir: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_sft(
    model: DeepKediForCausalLM,
    tokenizer: DeepKediTokenizer,
    train_examples: list[dict[str, Any]],
    output_dir: str | Path,
    epochs: int = 3,
    batch_size: int = 8,
    grad_accum_steps: int = 2,
    lr: float = 2e-4,
    max_length: int = 384,
    dtype_name: str = "bf16",
    train_on_thinking: bool = True,
    seed: int = 42,
    save_final: bool = True,
    verbose: bool = True,
) -> SFTResult:
    """Fine-tune a DeepKedi model with exact assistant-only loss masking."""
    seed_everything(seed)
    device = get_device()
    model = model.to(device)
    model.train()

    ds = SFTConversationDataset(
        train_examples,
        tokenizer=tokenizer,
        max_length=max_length,
        train_on_thinking=train_on_thinking,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=partial(collate_sft_batch, pad_id=tokenizer.pad_id),
    )

    total_steps = max(1, (len(loader) * epochs) // max(grad_accum_steps, 1))
    optimizer = build_optimizer(model, optimizer_name="adamw", lr=lr, weight_decay=0.01)
    lr_mult = build_lr_schedule("cosine", max_steps=total_steps, warmup_steps=max(2, total_steps // 10))
    base_lrs = [g["lr"] for g in optimizer.param_groups]

    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    opt_step = 0
    initial_loss: float | None = None
    final_loss = float("inf")

    for ep in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_cnt = 0
        for batch_idx, (input_ids, labels) in enumerate(loader, start=1):
            input_ids = input_ids.to(device)
            labels = labels.to(device)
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

                avg_l = accum_loss / max(accum_cnt, 1)
                if initial_loss is None:
                    initial_loss = avg_l
                final_loss = avg_l
                accum_loss = 0.0
                accum_cnt = 0

                if opt_step == 1 or opt_step % 10 == 0 or opt_step == total_steps:
                    rec = {"epoch": ep, "step": opt_step, "loss": round(final_loss, 4)}
                    history.append(rec)
                    if verbose:
                        print(f"  [SFT] epoch {ep}/{epochs} step {opt_step}/{total_steps} | loss={final_loss:.4f}")

    wall_s = time.perf_counter() - t0
    ckpt_dir: str | None = None
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    if save_final:
        ckpt_dir = str(save_checkpoint(model, out_path / "checkpoint_sft"))

    res = SFTResult(
        epochs=epochs,
        steps=opt_step,
        initial_loss=round(initial_loss or final_loss, 4),
        final_loss=round(final_loss, 4),
        wall_seconds=round(wall_s, 2),
        history=history,
        checkpoint_dir=ckpt_dir,
    )
    (out_path / "sft_summary.json").write_text(json.dumps(res.to_dict(), indent=2), encoding="utf-8")
    return res
