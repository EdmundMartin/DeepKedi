"""Multi-benchmark evaluation harness: Loop Scaling, Multi-Hop Reasoning, Recall, & Tool Use."""

from __future__ import annotations

from typing import Any
import math
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from deepkedi.data.shards import loss_to_bpb
from deepkedi.models import DeepKediForCausalLM
from deepkedi.tokenizer import DeepKediTokenizer
from deepkedi.train.grpo import compute_tool_math_reward
from deepkedi.train.optimizer import build_lr_schedule, build_optimizer
from deepkedi.train.pretrain import eval_lm_loss
from deepkedi.train.rocm_utils import clear_gpu_memory, get_autocast_ctx, get_device, seed_everything


@torch.no_grad()
def eval_test_time_loop_scaling(
    model: DeepKediForCausalLM,
    val_loader: DataLoader,
    loop_counts: list[int] = [2, 3, 4, 6, 8],
    dtype_name: str = "bf16",
    max_batches: int = 20,
    bytes_per_token: float = 4.0,
) -> list[dict[str, Any]]:
    """Evaluate a trained Looped model across different inference loop counts K."""
    device = next(model.parameters()).device
    results: list[dict[str, Any]] = []
    for k in loop_counts:
        t0 = time.perf_counter()
        val_loss = eval_lm_loss(
            model, val_loader, device, dtype_name=dtype_name, max_batches=max_batches, num_loops=k
        )
        elapsed = time.perf_counter() - t0
        results.append(
            {
                "num_loops": k,
                "effective_depth": model.count_parameters(num_loops=k)["effective_depth"],
                "val_loss": round(val_loss, 4),
                "val_bpb": round(loss_to_bpb(val_loss, bytes_per_token), 4),
                "val_ppl": round(math.exp(min(val_loss, 20.0)), 2),
                "eval_s": round(elapsed, 2),
            }
        )
    return results


def _encode_qa_supervised(
    items: list[dict[str, Any]],
    tokenizer: DeepKediTokenizer,
    max_len: int = 192,
    supervise_prompt: bool = True,
) -> list[tuple[list[int], list[int], int]]:
    """Encode ``prompt + answer + eos`` returning ``(input_ids, answer_labels, prompt_len)``."""
    pairs: list[tuple[list[int], list[int], int]] = []
    for it in items:
        p_ids = tokenizer.encode(it["prompt"], add_special_tokens=False)
        a_ids = tokenizer.encode(it["answer"], add_special_tokens=False) + [tokenizer.eos_id]
        inp = (p_ids + a_ids)[:max_len]
        if supervise_prompt:
            ans_lab = ([-100] * len(p_ids) + a_ids)[:max_len]
        else:
            ans_lab = ([-100] * len(p_ids) + a_ids)[:max_len]
        pairs.append((inp, ans_lab, len(p_ids)))
    return pairs


def _collate_qa(
    batch: list[tuple[list[int], list[int], int]], pad_id: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_l = max(len(x) for x, _, _ in batch)
    xs = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
    ans_ys = torch.full((len(batch), max_l), -100, dtype=torch.long)
    full_ys = torch.full((len(batch), max_l), -100, dtype=torch.long)
    for i, (inp, lab, _) in enumerate(batch):
        t_inp = torch.tensor(inp, dtype=torch.long)
        xs[i, : len(inp)] = t_inp
        ans_ys[i, : len(lab)] = torch.tensor(lab, dtype=torch.long)
        full_ys[i, : len(inp)] = t_inp
    return xs, ans_ys, full_ys


@torch.no_grad()
def _eval_qa_exact_match(
    model: DeepKediForCausalLM,
    tokenizer: DeepKediTokenizer,
    eval_items: list[dict[str, Any]],
    num_loops: int | None = None,
    max_new_tokens: int = 6,
) -> float:
    model.eval()
    device = next(model.parameters()).device
    correct = 0
    stop_ids = {tokenizer.eos_id, tokenizer.im_end_id}
    for it in eval_items:
        p_ids = tokenizer.encode(it["prompt"], add_special_tokens=False)
        x = torch.tensor([p_ids], dtype=torch.long, device=device)
        gen = model.generate(
            x,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            stop_token_ids=stop_ids,
            num_loops=num_loops,
        )
        pred_ids = gen[0, len(p_ids) :].tolist()
        pred = tokenizer.decode(pred_ids, skip_special_tokens=True).strip()
        ans = it["answer"].strip()
        if pred.startswith(ans) or pred == ans:
            correct += 1
    return correct / max(len(eval_items), 1)


def eval_multihop_accuracy(
    model: DeepKediForCausalLM,
    tokenizer: DeepKediTokenizer,
    eval_items: list[dict[str, Any]],
    num_loops: int | None = None,
) -> float:
    return _eval_qa_exact_match(model, tokenizer, eval_items, num_loops=num_loops, max_new_tokens=4)


def eval_recall_accuracy(
    model: DeepKediForCausalLM,
    tokenizer: DeepKediTokenizer,
    eval_items: list[dict[str, Any]],
    num_loops: int | None = None,
) -> float:
    return _eval_qa_exact_match(model, tokenizer, eval_items, num_loops=num_loops, max_new_tokens=5)


def train_and_eval_probe_task(
    model: DeepKediForCausalLM,
    tokenizer: DeepKediTokenizer,
    train_items: list[dict[str, Any]],
    eval_id_items: list[dict[str, Any]],
    eval_ood_items: list[dict[str, Any]] | None = None,
    steps: int = 250,
    batch_size: int = 32,
    lr: float = 1e-3,
    dtype_name: str = "bf16",
    seed: int = 42,
    loop_extrapolation_ks: list[int] | None = None,
) -> dict[str, Any]:
    """Train a model from scratch on a controlled algorithmic probe (Multi-Hop / Recall).

    Directly measures architectural inductive bias for multi-step reasoning,
    OOD depth generalization, and test-time loop extrapolation!
    """
    seed_everything(seed)
    clear_gpu_memory()
    device = get_device()
    model = model.to(device)
    model.train()

    encoded = _encode_qa_supervised(train_items, tokenizer)
    optimizer = build_optimizer(model, optimizer_name="adamw", lr=lr, weight_decay=0.01)
    lr_mult = build_lr_schedule("cosine", max_steps=steps, warmup_steps=max(10, steps // 10))
    base_lrs = [g["lr"] for g in optimizer.param_groups]

    t0 = time.perf_counter()
    final_loss = 0.0
    n_train = len(encoded)
    for step in range(steps):
        m = lr_mult(step)
        for g, blr in zip(optimizer.param_groups, base_lrs):
            g["lr"] = blr * m

        # Sample random minibatch
        idxs = torch.randint(0, n_train, (batch_size,)).tolist()
        batch = [encoded[i] for i in idxs]
        x, ans_y, full_y = _collate_qa(batch, pad_id=tokenizer.pad_id)
        x, ans_y, full_y = x.to(device), ans_y.to(device), full_y.to(device)

        optimizer.zero_grad(set_to_none=True)
        with get_autocast_ctx(dtype_name, device):
            out = model(x, labels=ans_y)
            assert out.loss is not None
            # Small auxiliary prompt LM loss helps scratch embeddings learn syntax quickly
            shift_logits = out.logits[:, :-1, :].contiguous().float()
            shift_full = full_y[:, 1:].contiguous()
            prompt_ce = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_full.view(-1),
                ignore_index=-100,
            )
            total_loss = out.loss + 0.15 * prompt_ce
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        final_loss = float(out.lm_loss.item()) if out.lm_loss is not None else float(out.loss.item())

    wall_s = time.perf_counter() - t0
    id_acc = _eval_qa_exact_match(model, tokenizer, eval_id_items)
    res: dict[str, Any] = {
        "arch": model.cfg.arch_family,
        "params_M": round(model.count_parameters()["total"] / 1e6, 2),
        "final_loss": round(final_loss, 4),
        "id_acc": round(id_acc, 4),
        "wall_s": round(wall_s, 2),
    }
    if eval_ood_items:
        ood_acc = _eval_qa_exact_match(model, tokenizer, eval_ood_items)
        res["ood_acc"] = round(ood_acc, 4)
        if model.is_looped and loop_extrapolation_ks:
            loop_ood: dict[str, float] = {}
            for k in loop_extrapolation_ks:
                loop_ood[f"K={k}"] = round(
                    _eval_qa_exact_match(model, tokenizer, eval_ood_items, num_loops=k), 4
                )
            res["ood_loop_scaling"] = loop_ood
    return res


@torch.no_grad()
def eval_tool_protocol(
    model: DeepKediForCausalLM,
    tokenizer: DeepKediTokenizer,
    eval_prompts: list[dict[str, Any]],
    max_new_tokens: int = 96,
    num_loops: int | None = None,
) -> dict[str, Any]:
    """Evaluate System + Thinking + Tool-Call protocol compliance and verifiable accuracy."""
    model.eval()
    device = next(model.parameters()).device
    stop_ids = {tokenizer.im_end_id, tokenizer.eos_id}

    totals = {"total": 0.0, "format": 0.0, "think": 0.0, "tool": 0.0, "answer": 0.0}
    samples: list[dict[str, Any]] = []

    for idx, item in enumerate(eval_prompts):
        prompt_str = tokenizer.render_chat(
            item["messages"],
            tools=item.get("tools"),
            add_generation_prompt=True,
            add_bos=True,
        )
        p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        x = torch.tensor([p_ids], dtype=torch.long, device=device)
        gen = model.generate(
            x,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            stop_token_ids=stop_ids,
            num_loops=num_loops,
        )
        raw = tokenizer.decode(gen[0, len(p_ids) :].tolist(), skip_special_tokens=False)
        scores = compute_tool_math_reward(raw, item, tokenizer)
        for k in totals:
            totals[k] += scores[k]
        if idx < 4:
            samples.append(
                {
                    "user": item["messages"][-1].content,
                    "expected_tool": item.get("expected_tool"),
                    "expected_answer": item.get("expected_answer"),
                    "raw_output": raw,
                    "scores": scores,
                }
            )

    n = max(len(eval_prompts), 1)
    return {
        "n_eval": n,
        "mean_reward": round(totals["total"] / n, 4),
        "format_valid_rate": round((totals["format"] / 0.20) / n, 4),
        "thinking_rate": round((totals["think"] / 0.20) / n, 4),
        "tool_decision_acc": round((totals["tool"] / 0.30) / n, 4),
        "verifiable_answer_acc": round((totals["answer"] / 0.30) / n, 4),
        "samples": samples,
    }
