"""Downstream benchmark suite for DeepKedi checkpoints (runs locally on AMD ROCm / CUDA / CPU).

Measures apples-to-apples capability across Stage 1 (Pretrain) -> Stage 2 (Anneal) -> Stage 3 (SFT+RL):
  1. Zero-shot multiple-choice accuracy (length-normalized log-likelihood, standard lm-eval protocol):
       - SciQ (Science QA, 4-way, random=25%)
       - ARC-Easy (Science & Reasoning, 4-way, random=25%)
       - ARC-Challenge (Harder Science Reasoning, 4-way, random=25%)
       - HellaSwag (General Commonsense, 4-way, random=25%)
  2. Live Python Code Generation Pass@1 (sandboxed subprocess unit tests).
  3. Local GPU inference speed (prefill & KV-cached decode tok/s, peak VRAM MB).
  4. Qualitative generation samples across General, Science, Code, and Math.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from datasets import load_dataset
import torch
import torch.nn.functional as F

from deepkedi.models import DeepKediForCausalLM
from deepkedi.tokenizer import DeepKediTokenizer
from deepkedi.train.rocm_utils import (
    configure_rocm_env,
    get_autocast_ctx,
    get_device,
    load_checkpoint,
    peak_vram_mb,
)


@torch.no_grad()
def _score_continuations_batched(
    model: DeepKediForCausalLM,
    tok: DeepKediTokenizer,
    pairs: list[tuple[str, str]],
    device: torch.device,
    dtype_name: str,
    batch_size: int = 32,
) -> list[float]:
    """Return length-normalized average log-probability for each ``(context, continuation)`` pair.

    Uses right-padding batched causal forward passes (exact because causal attention never attends right).
    """
    prepared: list[tuple[int, list[int], int]] = []
    scores = [-1e9] * len(pairs)
    for idx, (context, continuation) in enumerate(pairs):
        ctx_ids = tok.encode(context, add_special_tokens=False)
        cont_ids = tok.encode(continuation, add_special_tokens=False)
        if not cont_ids:
            continue
        full = (ctx_ids + cont_ids)[-model.cfg.max_seq_len :]
        cont_len = min(len(cont_ids), len(full) - 1)
        if cont_len <= 0:
            continue
        prepared.append((idx, full, cont_len))

    # Sort by length to minimize wasted padding tokens inside each batch
    prepared.sort(key=lambda item: len(item[1]))
    pad_id = tok.pad_id

    for start_i in range(0, len(prepared), batch_size):
        chunk = prepared[start_i : start_i + batch_size]
        max_len = max(len(full) for _, full, _ in chunk)
        bsz = len(chunk)
        x = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
        for row_i, (_, full, _) in enumerate(chunk):
            x[row_i, : len(full)] = torch.tensor(full, dtype=torch.long, device=device)
        with get_autocast_ctx(dtype_name, device):
            logits = model(x).logits  # [B, max_len, V]
        for row_i, (orig_idx, full, cont_len) in enumerate(chunk):
            seq_len = len(full)
            c_start = seq_len - cont_len
            target_logits = logits[row_i, c_start - 1 : seq_len - 1].float()  # [cont_len, V]
            targets = x[row_i, c_start:seq_len]
            log_probs = F.log_softmax(target_logits, dim=-1)
            token_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            scores[orig_idx] = float(token_lp.mean().item())
    return scores


def eval_mc_task(
    model: DeepKediForCausalLM,
    tok: DeepKediTokenizer,
    items: list[tuple[str, list[str], int]],
    device: torch.device,
    dtype_name: str,
    name: str,
    batch_size: int = 32,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    flat_pairs: list[tuple[str, str]] = []
    offsets: list[tuple[int, int, int]] = []
    for ctx, choices, gold in items:
        s_idx = len(flat_pairs)
        for c in choices:
            flat_pairs.append((ctx, " " + c.strip()))
        offsets.append((s_idx, len(choices), gold))

    flat_scores = _score_continuations_batched(
        model, tok, flat_pairs, device, dtype_name, batch_size=batch_size
    )
    correct = 0
    for s_idx, n_choices, gold in offsets:
        c_scores = flat_scores[s_idx : s_idx + n_choices]
        pred = int(max(range(n_choices), key=lambda i: c_scores[i]))
        if pred == gold:
            correct += 1
    acc = correct / max(len(items), 1)
    elapsed = time.perf_counter() - t0
    print(f"  [{name:14s}] {correct:3d}/{len(items):3d} = {acc:6.2%} (random=25.0%) | {elapsed:.1f}s", flush=True)
    return {"name": name, "correct": correct, "total": len(items), "acc": round(acc, 4), "seconds": round(elapsed, 1)}


def load_mc_benchmarks(n_samples: int = 200) -> dict[str, list[tuple[str, list[str], int]]]:
    tasks: dict[str, list[tuple[str, list[str], int]]] = {}

    # 1. SciQ (Science)
    sciq_ds = load_dataset("allenai/sciq", split="validation")
    sciq_items = []
    for row in list(sciq_ds)[:n_samples]:
        q = f"Question: {row['question']}\nAnswer:"
        choices = [row["correct_answer"], row["distractor1"], row["distractor2"], row["distractor3"]]
        sciq_items.append((q, choices, 0))
    tasks["SciQ"] = sciq_items

    # 2. ARC-Easy (Science & Reasoning)
    arc_e = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    arc_e_items = []
    for row in list(arc_e)[:n_samples]:
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        if row["answerKey"] in labels:
            gold = labels.index(row["answerKey"])
            arc_e_items.append((f"Question: {row['question']}\nAnswer:", texts, gold))
    tasks["ARC-Easy"] = arc_e_items

    # 3. ARC-Challenge (Hard Science)
    arc_c = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_c_items = []
    for row in list(arc_c)[:n_samples]:
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        if row["answerKey"] in labels:
            gold = labels.index(row["answerKey"])
            arc_c_items.append((f"Question: {row['question']}\nAnswer:", texts, gold))
    tasks["ARC-Challenge"] = arc_c_items

    # 4. HellaSwag (General Commonsense)
    hs = load_dataset("Rowan/hellaswag", split="validation")
    hs_items = []
    for row in list(hs)[:n_samples]:
        if row["label"] in {"0", "1", "2", "3"}:
            hs_items.append((row["ctx"], row["endings"], int(row["label"])))
    tasks["HellaSwag"] = hs_items

    return tasks


CODE_PROBES: list[dict[str, str]] = [
    {
        "name": "is_palindrome",
        "prompt": "def is_palindrome(s: str) -> bool:\n    \"\"\"Return True if string s reads the same forwards and backwards.\"\"\"\n",
        "test": "assert is_palindrome('racecar') is True\nassert is_palindrome('hello') is False\nassert is_palindrome('') is True\n",
    },
    {
        "name": "factorial",
        "prompt": "def factorial(n: int) -> int:\n    \"\"\"Return n! for non-negative integer n.\"\"\"\n",
        "test": "assert factorial(0) == 1\nassert factorial(1) == 1\nassert factorial(5) == 120\n",
    },
    {
        "name": "fibonacci",
        "prompt": "def fibonacci(n: int) -> int:\n    \"\"\"Return the n-th Fibonacci number with fibonacci(0)=0, fibonacci(1)=1.\"\"\"\n",
        "test": "assert fibonacci(0) == 0\nassert fibonacci(1) == 1\nassert fibonacci(7) == 13\n",
    },
    {
        "name": "sum_evens",
        "prompt": "def sum_evens(nums: list[int]) -> int:\n    \"\"\"Return the sum of all even integers in nums.\"\"\"\n",
        "test": "assert sum_evens([1, 2, 3, 4, 5, 6]) == 12\nassert sum_evens([1, 3, 5]) == 0\n",
    },
    {
        "name": "reverse_words",
        "prompt": "def reverse_words(s: str) -> str:\n    \"\"\"Reverse the order of space-separated words in s.\"\"\"\n",
        "test": "assert reverse_words('hello world') == 'world hello'\nassert reverse_words('a b c') == 'c b a'\n",
    },
    {
        "name": "is_prime",
        "prompt": "def is_prime(n: int) -> bool:\n    \"\"\"Return True if integer n is a prime number, else False.\"\"\"\n",
        "test": "assert is_prime(1) is False\nassert is_prime(2) is True\nassert is_prime(17) is True\nassert is_prime(18) is False\n",
    },
    {
        "name": "max_element",
        "prompt": "def max_element(nums: list[int]) -> int:\n    \"\"\"Return the largest integer in non-empty list nums.\"\"\"\n",
        "test": "assert max_element([3, 1, 9, 2]) == 9\nassert max_element([-5, -2, -10]) == -2\n",
    },
    {
        "name": "count_vowels",
        "prompt": "def count_vowels(s: str) -> int:\n    \"\"\"Count the number of vowels (a, e, i, o, u, case-insensitive) in s.\"\"\"\n",
        "test": "assert count_vowels('Hello World') == 3\nassert count_vowels('xyz') == 0\n",
    },
]


def _extract_python_func(prompt: str, completion: str) -> str:
    # Stop at the next top-level def/class/if __name__ or double newline dedent
    lines = completion.splitlines()
    kept: list[str] = []
    for ln in lines:
        if kept and ln and not ln.startswith((" ", "\t")):
            break
        kept.append(ln)
    return prompt + "\n".join(kept) + "\n"


def eval_code_probes(
    model: DeepKediForCausalLM, tok: DeepKediTokenizer, device: torch.device
) -> dict[str, Any]:
    passed = 0
    details = []
    for probe in CODE_PROBES:
        p_ids = tok.encode(probe["prompt"], add_special_tokens=False)
        x = torch.tensor([p_ids], dtype=torch.long, device=device)
        gen = model.generate(x, max_new_tokens=96, temperature=0.0, stop_token_ids={tok.eos_id, tok.im_end_id})
        comp = tok.decode(gen[0, len(p_ids) :].tolist(), skip_special_tokens=True)
        code = _extract_python_func(probe["prompt"], comp) + "\n" + probe["test"]
        ok = False
        err = ""
        try:
            proc = subprocess.run(
                [sys.executable, "-c", code], capture_output=True, text=True, timeout=3
            )
            ok = proc.returncode == 0
            if not ok:
                err = (proc.stderr or proc.stdout).strip().splitlines()[-1] if (proc.stderr or proc.stdout) else "failed"
        except Exception as exc:
            err = str(exc)
        if ok:
            passed += 1
        details.append({"name": probe["name"], "passed": ok, "error": err, "completion": comp[:240]})
        print(f"  [Code:{probe['name']:14s}] {'PASS' if ok else 'FAIL'} {('(' + err[:60] + ')') if not ok else ''}", flush=True)
    return {"passed": passed, "total": len(CODE_PROBES), "pass_at_1": round(passed / len(CODE_PROBES), 4), "details": details}


def benchmark_speed_and_samples(
    model: DeepKediForCausalLM, tok: DeepKediTokenizer, device: torch.device
) -> tuple[dict[str, float], list[dict[str, str]]]:
    prompts = [
        ("General", "The history of artificial intelligence began in the 1950s when"),
        ("Science", "Photosynthesis is the biological process by which plants convert sunlight into chemical energy. Specifically,"),
        ("Code", "def binary_search(arr: list[int], target: int) -> int:\n    \"\"\"Return index of target in sorted arr, or -1 if not found.\"\"\"\n"),
        ("Math", "Problem: Solve the quadratic equation x^2 - 5x + 6 = 0.\nSolution: Factoring the quadratic expression, we get"),
    ]
    samples = []
    total_gen_toks = 0
    total_gen_s = 0.0

    for domain, prompt in prompts:
        p_ids = tok.encode(prompt, add_special_tokens=False)
        x = torch.tensor([p_ids], dtype=torch.long, device=device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen = model.generate(x, max_new_tokens=80, temperature=0.3, top_p=0.9, stop_token_ids={tok.eos_id, tok.im_end_id})
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        n_new = gen.size(1) - len(p_ids)
        total_gen_toks += n_new
        total_gen_s += dt
        out_text = tok.decode(gen[0, len(p_ids) :].tolist(), skip_special_tokens=True)
        samples.append({"domain": domain, "prompt": prompt, "completion": out_text})

    speed = {
        "decode_tok_per_s": round(total_gen_toks / max(total_gen_s, 1e-6), 1),
        "peak_vram_mb": round(peak_vram_mb(), 1),
    }
    return speed, samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark DeepKedi checkpoint on Science, Commonsense, Code, and Speed.")
    parser.add_argument("--checkpoint-dir", type=str, required=True)
    parser.add_argument("--tokenizer-dir", type=str, required=True)
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--mc-samples", type=int, default=200)
    parser.add_argument("--dtype", type=str, default="bf16")
    args = parser.parse_args()

    configure_rocm_env(enable_experimental_sdpa=True)
    device = get_device()
    tok = DeepKediTokenizer.from_pretrained(args.tokenizer_dir)
    model = load_checkpoint(args.checkpoint_dir, device=device)
    if args.dtype == "bf16" and device.type == "cuda":
        model = model.to(torch.bfloat16)
    elif args.dtype == "fp16" and device.type == "cuda":
        model = model.to(torch.float16)
    model.eval()
    p = model.count_parameters()
    print(f"Loaded {model.cfg.name} ({p['total']/1e6:.1f}M tot / {p['active_total_per_token']/1e6:.1f}M act) on {device}")

    print("\n=== 1. Zero-Shot Multiple-Choice Benchmarks ===")
    mc_tasks = load_mc_benchmarks(n_samples=args.mc_samples)
    mc_results = [eval_mc_task(model, tok, items, device, args.dtype, name) for name, items in mc_tasks.items()]

    print("\n=== 2. Live Python Code Execution (Pass@1, Greedy) ===")
    code_res = eval_code_probes(model, tok, device)
    print(f"  Code Pass@1: {code_res['passed']}/{code_res['total']} ({code_res['pass_at_1']:.1%})")

    print("\n=== 3. Local Inference Speed & Live Generations ===")
    speed, samples = benchmark_speed_and_samples(model, tok, device)
    print(f"  Local decode speed: {speed['decode_tok_per_s']} tok/s | Peak VRAM: {speed['peak_vram_mb']} MB\n")
    for s in samples:
        print(f"--- [{s['domain']}] ---")
        print(s["prompt"] + s["completion"] + "\n")

    report = {
        "checkpoint": args.checkpoint_dir,
        "model": model.cfg.name,
        "params": p,
        "mc_benchmarks": mc_results,
        "code_probes": code_res,
        "speed": speed,
        "samples": samples,
    }
    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved full benchmark report to {out_p}")


if __name__ == "__main__":
    main()
