"""Full official-split release benchmark suite for DeepKedi base models.

Matches lm-evaluation-harness and LittleKedi model-card protocols:
  1. Zero-shot multiple-choice (full official splits, both acc_norm [char-normalized] and acc [raw]):
       - SciQ (test, 1,000 items, with supporting passage)
       - ARC-Easy (test, 2,376 items)
       - ARC-Challenge (test, 1,172 items)
       - HellaSwag (validation, 10,042 items)
  2. MMLU (cais/mmlu, all 57 subjects, 14,042 test questions):
       - Cloze (0-shot, log-prob per UTF-8 byte)
       - Letter (up to 5-shot from dev split, comparing " A"-" D")
       - Breakdown by STEM, Humanities, Social Sciences, Other, and Biology & medicine
  3. Live Python Code Execution (Pass@1, greedy, sandboxed unit tests)
  4. MoE Expert Utilization Audit on held-out Stage 2 validation shards
  5. Qualitative 3-seed factual, arithmetic, code, and prose probes
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

from datasets import load_dataset
import numpy as np
import torch
import torch.nn.functional as F

from deepkedi.models import DeepKediForCausalLM
from deepkedi.models.moe import DeepSeekMoE
from deepkedi.tokenizer import DeepKediTokenizer
from deepkedi.train.rocm_utils import (
    configure_rocm_env,
    get_autocast_ctx,
    get_device,
    load_checkpoint,
    peak_vram_mb,
)

# Official MMLU 57-subject category mapping
MMLU_SUBCATEGORIES: dict[str, str] = {
    # STEM (19)
    "abstract_algebra": "STEM",
    "astronomy": "STEM",
    "college_biology": "STEM",
    "college_chemistry": "STEM",
    "college_computer_science": "STEM",
    "college_mathematics": "STEM",
    "college_physics": "STEM",
    "computer_security": "STEM",
    "conceptual_physics": "STEM",
    "electrical_engineering": "STEM",
    "elementary_mathematics": "STEM",
    "high_school_biology": "STEM",
    "high_school_chemistry": "STEM",
    "high_school_computer_science": "STEM",
    "high_school_mathematics": "STEM",
    "high_school_physics": "STEM",
    "high_school_statistics": "STEM",
    "machine_learning": "STEM",
    "anatomy": "STEM",
    # Humanities (13)
    "formal_logic": "Humanities",
    "high_school_european_history": "Humanities",
    "high_school_us_history": "Humanities",
    "high_school_world_history": "Humanities",
    "international_law": "Humanities",
    "jurisprudence": "Humanities",
    "logical_fallacies": "Humanities",
    "moral_disputes": "Humanities",
    "moral_scenarios": "Humanities",
    "philosophy": "Humanities",
    "prehistory": "Humanities",
    "professional_law": "Humanities",
    "world_religions": "Humanities",
    # Social Sciences (12)
    "econometrics": "Social Sciences",
    "high_school_geography": "Social Sciences",
    "high_school_government_and_politics": "Social Sciences",
    "high_school_macroeconomics": "Social Sciences",
    "high_school_microeconomics": "Social Sciences",
    "high_school_psychology": "Social Sciences",
    "human_sexuality": "Social Sciences",
    "professional_psychology": "Social Sciences",
    "public_relations": "Social Sciences",
    "security_studies": "Social Sciences",
    "sociology": "Social Sciences",
    "us_foreign_policy": "Social Sciences",
    # Other (13)
    "business_ethics": "Other",
    "clinical_knowledge": "Other",
    "college_medicine": "Other",
    "global_facts": "Other",
    "human_aging": "Other",
    "management": "Other",
    "marketing": "Other",
    "medical_genetics": "Other",
    "miscellaneous": "Other",
    "nutrition": "Other",
    "professional_accounting": "Other",
    "professional_medicine": "Other",
    "virology": "Other",
}

MMLU_BIO_MED: set[str] = {
    "anatomy",
    "clinical_knowledge",
    "college_biology",
    "college_medicine",
    "high_school_biology",
    "human_aging",
    "medical_genetics",
    "nutrition",
    "professional_medicine",
    "virology",
}


def _clean_hellaswag(text: str) -> str:
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text.strip()


@torch.no_grad()
def _score_pairs_raw_and_norm(
    model: DeepKediForCausalLM,
    tok: DeepKediTokenizer,
    pairs: list[tuple[str, str]],
    device: torch.device,
    dtype_name: str,
    batch_size: int = 64,
    norm_mode: str = "char",
    progress_label: str = "",
) -> tuple[list[float], list[float]]:
    """Return ``(raw_sum_lp, norm_lp)`` for every ``(context, continuation)`` pair.

    Uses length-sorted right-padded batched forward passes (mathematically exact under causal masking).
    """
    n_pairs = len(pairs)
    raw_scores = [-1e9] * n_pairs
    norm_scores = [-1e9] * n_pairs
    prepared: list[tuple[int, list[int], int, int]] = []
    max_seq = model.cfg.max_seq_len

    for idx, (ctx, cont) in enumerate(pairs):
        ctx_ids = tok.encode(ctx, add_special_tokens=False)
        cont_ids = tok.encode(cont, add_special_tokens=False)
        if not cont_ids:
            continue
        # Keep the full continuation and truncate context from the left if needed
        if len(ctx_ids) + len(cont_ids) > max_seq:
            keep_ctx = max(1, max_seq - len(cont_ids))
            ctx_ids = ctx_ids[-keep_ctx:]
        full = (ctx_ids + cont_ids)[-max_seq:]
        cont_len = min(len(cont_ids), len(full) - 1)
        if cont_len <= 0:
            continue
        if norm_mode == "byte":
            denom = len(cont.encode("utf-8"))
        elif norm_mode == "token":
            denom = cont_len
        else:
            denom = len(cont)
        prepared.append((idx, full, cont_len, max(denom, 1)))

    prepared.sort(key=lambda item: len(item[1]))
    pad_id = tok.pad_id
    # Build token-budgeted batches so long sequences (e.g. SciQ passages / 5-shot MMLU)
    # never spike VRAM or trigger Windows ROCm TDR timeouts.
    max_batch_tokens = 2048
    batches: list[list[tuple[int, list[int], int, int]]] = []
    cur_b: list[tuple[int, list[int], int, int]] = []
    for item in prepared:
        item_len = len(item[1])
        if cur_b and (len(cur_b) >= batch_size or (len(cur_b) + 1) * item_len > max_batch_tokens):
            batches.append(cur_b)
            cur_b = []
        cur_b.append(item)
    if cur_b:
        batches.append(cur_b)

    total_batches = len(batches)
    t0 = time.perf_counter()

    for b_idx, chunk in enumerate(batches):
        max_len = len(chunk[-1][1])
        bsz = len(chunk)
        x = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
        for row_i, (_, full, _, _) in enumerate(chunk):
            x[row_i, : len(full)] = torch.tensor(full, dtype=torch.long, device=device)

        with get_autocast_ctx(dtype_name, device):
            logits = model(x).logits  # [B, T, V]

        for row_i, (orig_idx, full, cont_len, denom) in enumerate(chunk):
            seq_len = len(full)
            c_start = seq_len - cont_len
            target_logits = logits[row_i, c_start - 1 : seq_len - 1].float()
            targets = x[row_i, c_start:seq_len]
            log_probs = F.log_softmax(target_logits, dim=-1)
            token_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            lp_sum = float(token_lp.sum().item())
            raw_scores[orig_idx] = lp_sum
            norm_scores[orig_idx] = lp_sum / float(denom)

        del x, logits
        if progress_label and total_batches >= 20 and ((b_idx + 1) % max(1, total_batches // 4) == 0):
            pct = 100.0 * (b_idx + 1) / total_batches
            print(f"    [{progress_label}] {pct:5.1f}% ({time.perf_counter() - t0:.1f}s)", flush=True)

    return raw_scores, norm_scores


def eval_mc_full(
    model: DeepKediForCausalLM,
    tok: DeepKediTokenizer,
    items: list[tuple[str, list[str], int]],
    device: torch.device,
    dtype_name: str,
    name: str,
    batch_size: int = 64,
    norm_mode: str = "char",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    flat_pairs: list[tuple[str, str]] = []
    offsets: list[tuple[int, int, int]] = []
    for ctx, choices, gold in items:
        s_idx = len(flat_pairs)
        for c in choices:
            flat_pairs.append((ctx, " " + c.strip()))
        offsets.append((s_idx, len(choices), gold))

    raw_s, norm_s = _score_pairs_raw_and_norm(
        model, tok, flat_pairs, device, dtype_name, batch_size=batch_size, norm_mode=norm_mode, progress_label=name
    )

    c_raw = 0
    c_norm = 0
    for s_idx, n_ch, gold in offsets:
        r_slice = raw_s[s_idx : s_idx + n_ch]
        n_slice = norm_s[s_idx : s_idx + n_ch]
        if int(max(range(n_ch), key=lambda i: r_slice[i])) == gold:
            c_raw += 1
        if int(max(range(n_ch), key=lambda i: n_slice[i])) == gold:
            c_norm += 1

    n = max(len(items), 1)
    acc = c_raw / n
    acc_norm = c_norm / n
    se_norm = math.sqrt(acc_norm * (1.0 - acc_norm) / n)
    se_raw = math.sqrt(acc * (1.0 - acc) / n)
    elapsed = time.perf_counter() - t0
    print(
        f"  [{name:14s}] acc_norm={acc_norm:6.2%} +/- {se_norm:4.2%} | acc={acc:6.2%} | n={len(items):5d} | {elapsed:.1f}s",
        flush=True,
    )
    return {
        "name": name,
        "items": len(items),
        "correct_norm": c_norm,
        "acc_norm": round(acc_norm, 4),
        "se_norm": round(se_norm, 4),
        "correct_raw": c_raw,
        "acc": round(acc, 4),
        "se_raw": round(se_raw, 4),
        "seconds": round(elapsed, 1),
    }


@torch.no_grad()
def eval_mmlu_full(
    model: DeepKediForCausalLM,
    tok: DeepKediTokenizer,
    device: torch.device,
    dtype_name: str,
    batch_size_cloze: int = 64,
    batch_size_letter: int = 16,
    cloze_only: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ds_test = load_dataset("cais/mmlu", "all", split="test")
    ds_dev = load_dataset("cais/mmlu", "all", split="dev")

    dev_by_subj: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in ds_dev:
        dev_by_subj[row["subject"]].append(row)

    letters = ["A", "B", "C", "D"]
    letter_tok_ids = [tok.encode(" " + ch, add_special_tokens=False)[-1] for ch in letters]
    max_seq = model.cfg.max_seq_len

    # ---- 1. MMLU Cloze (0-shot, log-prob per byte) ----
    cloze_pairs: list[tuple[str, str]] = []
    meta_rows: list[tuple[str, int, int]] = []  # (subject, gold, n_choices)
    for row in ds_test:
        subj = row["subject"]
        gold = int(row["answer"])
        q = row["question"].strip()
        choices = row["choices"]
        ctx = f"Question: {q}\nAnswer:"
        for c in choices:
            cloze_pairs.append((ctx, " " + str(c).strip()))
        meta_rows.append((subj, gold, len(choices)))

    print(f"  [MMLU Cloze] Scoring {len(meta_rows):,} questions ({len(cloze_pairs):,} pairs)...", flush=True)
    _, cloze_norm = _score_pairs_raw_and_norm(
        model,
        tok,
        cloze_pairs,
        device,
        dtype_name,
        batch_size=batch_size_cloze,
        norm_mode="byte",
        progress_label="MMLU-Cloze",
    )

    cloze_cat_ok: dict[str, int] = defaultdict(int)
    cloze_cat_tot: dict[str, int] = defaultdict(int)
    cloze_biomed_ok = 0
    cloze_biomed_tot = 0
    cloze_ok = 0
    cursor = 0
    for subj, gold, n_ch in meta_rows:
        scores = cloze_norm[cursor : cursor + n_ch]
        cursor += n_ch
        pred = int(max(range(n_ch), key=lambda i: scores[i]))
        hit = int(pred == gold)
        cloze_ok += hit
        cat = MMLU_SUBCATEGORIES.get(subj, "Other")
        cloze_cat_ok[cat] += hit
        cloze_cat_tot[cat] += 1
        if subj in MMLU_BIO_MED:
            cloze_biomed_ok += hit
            cloze_biomed_tot += 1

    # ---- 2. MMLU Letter (up to 5-shot from dev split, single forward pass per question!) ----
    letter_items: list[tuple[int, list[int], str, int]] = []
    skipped = 0
    few_shot_counts: list[int] = []
    letter_cat_ok: dict[str, int] = defaultdict(int)
    letter_cat_tot: dict[str, int] = defaultdict(int)
    letter_biomed_ok = 0
    letter_biomed_tot = 0
    letter_ok = 0

    if not cloze_only:
        def _fmt_q(row: dict[str, Any], include_ans: bool) -> str:
            ch = row["choices"]
            s = (
                f"{row['question'].strip()}\n"
                f"A. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\n"
                f"Answer:"
            )
            if include_ans:
                s += f" {letters[int(row['answer'])]}\n\n"
            return s

        for idx, row in enumerate(ds_test):
            subj = row["subject"]
            header = f"The following are multiple choice questions (with answers) about {subj.replace('_', ' ')}.\n\n"
            q_str = _fmt_q(row, include_ans=False)
            q_ids = tok.encode(q_str, add_special_tokens=False)
            h_ids = tok.encode(header, add_special_tokens=False)
            if len(h_ids) + len(q_ids) >= max_seq - 2:
                if len(q_ids) >= max_seq - 2:
                    skipped += 1
                    continue
                h_ids = []

            shots_ids: list[int] = []
            n_shots = 0
            for d_row in dev_by_subj.get(subj, [])[:5]:
                d_ids = tok.encode(_fmt_q(d_row, include_ans=True), add_special_tokens=False)
                if len(h_ids) + len(shots_ids) + len(d_ids) + len(q_ids) <= max_seq - 2:
                    shots_ids.extend(d_ids)
                    n_shots += 1
            full_ids = h_ids + shots_ids + q_ids
            few_shot_counts.append(n_shots)
            letter_items.append((idx, full_ids, subj, int(row["answer"])))

        print(
            f"  [MMLU Letter] Scoring {len(letter_items):,} questions (skipped {skipped}, avg {np.mean(few_shot_counts):.2f}-shot)...",
            flush=True,
        )
        letter_items.sort(key=lambda it: len(it[1]))
        pad_id = tok.pad_id
        max_letter_tokens = 2048
        l_batches: list[list[tuple[int, list[int], str, int]]] = []
        cur_lb: list[tuple[int, list[int], str, int]] = []
        for item in letter_items:
            ilen = len(item[1])
            if cur_lb and (len(cur_lb) >= batch_size_letter or (len(cur_lb) + 1) * ilen > max_letter_tokens):
                l_batches.append(cur_lb)
                cur_lb = []
            cur_lb.append(item)
        if cur_lb:
            l_batches.append(cur_lb)
        total_b = len(l_batches)
        t_let = time.perf_counter()

        for b_idx, chunk in enumerate(l_batches):
            max_len = len(chunk[-1][1])
            bsz = len(chunk)
            x = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
            last_pos = []
            for row_i, (_, full, _, _) in enumerate(chunk):
                x[row_i, : len(full)] = torch.tensor(full, dtype=torch.long, device=device)
                last_pos.append(len(full) - 1)
            with get_autocast_ctx(dtype_name, device):
                logits = model(x).logits  # [B, T, V]
            for row_i, (_, _, subj, gold) in enumerate(chunk):
                last_l = logits[row_i, last_pos[row_i]].float()
                l_scores = [float(last_l[tid].item()) for tid in letter_tok_ids]
                pred = int(max(range(4), key=lambda i: l_scores[i]))
                hit = int(pred == gold)
                letter_ok += hit
                cat = MMLU_SUBCATEGORIES.get(subj, "Other")
                letter_cat_ok[cat] += hit
                letter_cat_tot[cat] += 1
                if subj in MMLU_BIO_MED:
                    letter_biomed_ok += hit
                    letter_biomed_tot += 1
            del x, logits
            if total_b >= 20 and ((b_idx + 1) % max(1, total_b // 4) == 0):
                print(f"    [MMLU-Letter] {100.0*(b_idx+1)/total_b:5.1f}% ({time.perf_counter() - t_let:.1f}s)", flush=True)

    categories = {}
    for cat in ("STEM", "Humanities", "Social Sciences", "Other"):
        n_subj = sum(1 for v in MMLU_SUBCATEGORIES.values() if v == cat)
        categories[cat] = {
            "subjects": n_subj,
            "questions_cloze": cloze_cat_tot[cat],
            "questions_letter": letter_cat_tot[cat],
            "cloze_acc": round(cloze_cat_ok[cat] / max(cloze_cat_tot[cat], 1), 4),
            "letter_acc": round(letter_cat_ok[cat] / max(letter_cat_tot[cat], 1), 4),
        }

    n_cloze = len(meta_rows)
    n_letter = len(letter_items)
    res = {
        "cloze_acc": round(cloze_ok / max(n_cloze, 1), 4),
        "cloze_scored": n_cloze,
        "letter_acc": round(letter_ok / max(n_letter, 1), 4),
        "letter_scored": n_letter,
        "letter_skipped": skipped,
        "letter_avg_shots": round(float(np.mean(few_shot_counts)) if few_shot_counts else 0.0, 2),
        "categories": categories,
        "biology_medicine": {
            "subjects": len(MMLU_BIO_MED),
            "questions_cloze": cloze_biomed_tot,
            "cloze_acc": round(cloze_biomed_ok / max(cloze_biomed_tot, 1), 4),
            "letter_acc": round(letter_biomed_ok / max(letter_biomed_tot, 1), 4),
        },
        "seconds": round(time.perf_counter() - t0, 1),
    }
    print(
        f"  [MMLU Summary ] cloze={res['cloze_acc']:6.2%} (n={n_cloze}) | letter={res['letter_acc']:6.2%} (n={n_letter}, {res['letter_avg_shots']}-shot) | bio/med cloze={res['biology_medicine']['cloze_acc']:6.2%} | {res['seconds']:.1f}s",
        flush=True,
    )
    return res


@torch.no_grad()
def audit_moe_routing_on_val(
    model: DeepKediForCausalLM,
    val_dir: Path,
    device: torch.device,
    dtype_name: str,
    batches_per_domain: int = 8,
    seq_len: int = 2048,
) -> dict[str, Any]:
    """Measure per-expert routing counts across all 16 MoE layers on held-out Stage 2 val shards."""
    meta_path = val_dir / "mix_meta.json"
    if not meta_path.exists():
        return {}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    val_domains = meta.get("val_domains", {})
    dtype_np = np.uint16 if meta.get("dtype", "uint16") == "uint16" else np.uint32

    moe_layers: list[DeepSeekMoE] = [m for m in model.modules() if isinstance(m, DeepSeekMoE)]
    counts = [torch.zeros(m.num_routed_experts, dtype=torch.long) for m in moe_layers]
    hooks = []

    def _make_hook(layer_idx: int, moe: DeepSeekMoE):
        def _hook(_mod, inp, _out):
            x = inp[0].reshape(-1, inp[0].shape[-1])
            logits = moe.router(x).float()
            scores = torch.sigmoid(logits)
            sel = scores + moe.expert_bias.float() if moe.use_aux_free_balancing else scores
            _, topk = torch.topk(sel, k=moe.top_k, dim=-1)
            c = torch.bincount(topk.reshape(-1), minlength=moe.num_routed_experts).cpu()
            counts[layer_idx] += c

        return _hook

    for i, m in enumerate(moe_layers):
        hooks.append(m.register_forward_hook(_make_hook(i, m)))

    total_tokens = 0
    try:
        for dom, info in val_domains.items():
            p = val_dir / info["path"]
            if not p.exists():
                continue
            arr = np.memmap(p, dtype=dtype_np, mode="r")
            n_seqs = min(batches_per_domain * 4, (len(arr) - 1) // seq_len)
            for s in range(0, n_seqs, 4):
                bsz = min(4, n_seqs - s)
                batch = np.stack([arr[(s + j) * seq_len : (s + j + 1) * seq_len] for j in range(bsz)])
                x = torch.from_numpy(batch.astype(np.int64)).to(device)
                with get_autocast_ctx(dtype_name, device):
                    _ = model(x)
                total_tokens += bsz * seq_len
    finally:
        for h in hooks:
            h.remove()

    dead = sum(int((c == 0).sum().item()) for c in counts)
    ratios = [float(c.max().item() / max(c.float().mean().item(), 1e-6)) for c in counts]
    res = {
        "tokens_audited": total_tokens,
        "num_moe_layers": len(moe_layers),
        "total_routed_experts": sum(m.num_routed_experts for m in moe_layers),
        "dead_experts": dead,
        "median_max_over_mean_load": round(float(np.median(ratios)), 3) if ratios else 0.0,
        "worst_layer_max_over_mean_load": round(float(max(ratios)), 3) if ratios else 0.0,
    }
    print(
        f"  [MoE Audit    ] dead={dead}/{res['total_routed_experts']} | median max/mean={res['median_max_over_mean_load']}x | worst={res['worst_layer_max_over_mean_load']}x ({total_tokens:,} tok)",
        flush=True,
    )
    return res


CODE_PROBES: list[dict[str, str]] = [
    {
        "name": "is_palindrome",
        "prompt": 'def is_palindrome(s: str) -> bool:\n    """Return True if string s reads the same forwards and backwards."""\n',
        "test": "assert is_palindrome('racecar') is True\nassert is_palindrome('hello') is False\nassert is_palindrome('') is True\n",
    },
    {
        "name": "factorial",
        "prompt": 'def factorial(n: int) -> int:\n    """Return n! for non-negative integer n."""\n',
        "test": "assert factorial(0) == 1\nassert factorial(1) == 1\nassert factorial(5) == 120\n",
    },
    {
        "name": "fibonacci",
        "prompt": 'def fibonacci(n: int) -> int:\n    """Return the n-th Fibonacci number with fibonacci(0)=0, fibonacci(1)=1."""\n',
        "test": "assert fibonacci(0) == 0\nassert fibonacci(1) == 1\nassert fibonacci(7) == 13\n",
    },
    {
        "name": "sum_evens",
        "prompt": 'def sum_evens(nums: list[int]) -> int:\n    """Return the sum of all even integers in nums."""\n',
        "test": "assert sum_evens([1, 2, 3, 4, 5, 6]) == 12\nassert sum_evens([1, 3, 5]) == 0\n",
    },
    {
        "name": "reverse_words",
        "prompt": 'def reverse_words(s: str) -> str:\n    """Reverse the order of space-separated words in s."""\n',
        "test": "assert reverse_words('hello world') == 'world hello'\nassert reverse_words('a b c') == 'c b a'\n",
    },
    {
        "name": "is_prime",
        "prompt": 'def is_prime(n: int) -> bool:\n    """Return True if integer n is a prime number, else False."""\n',
        "test": "assert is_prime(1) is False\nassert is_prime(2) is True\nassert is_prime(17) is True\nassert is_prime(18) is False\n",
    },
    {
        "name": "max_element",
        "prompt": 'def max_element(nums: list[int]) -> int:\n    """Return the largest integer in non-empty list nums."""\n',
        "test": "assert max_element([3, 1, 9, 2]) == 9\nassert max_element([-5, -2, -10]) == -2\n",
    },
    {
        "name": "count_vowels",
        "prompt": 'def count_vowels(s: str) -> int:\n    """Count the number of vowels (a, e, i, o, u, case-insensitive) in s."""\n',
        "test": "assert count_vowels('Hello World') == 3\nassert count_vowels('xyz') == 0\n",
    },
    {
        "name": "binary_search",
        "prompt": 'def binary_search(arr: list[int], target: int) -> int:\n    """Return index of target in sorted arr, or -1 if not found."""\n',
        "test": "assert binary_search([1, 3, 5, 7, 9], 5) == 2\nassert binary_search([1, 3, 5, 7, 9], 4) == -1\nassert binary_search([], 1) == -1\n",
    },
]


def _extract_python_func(prompt: str, completion: str) -> str:
    """Extract the completed function body cleanly, stopping at top-level code or fences."""
    # Strip markdown fences if the model opens/closes one
    comp = completion.split("```", 1)[0]
    lines = comp.splitlines()
    kept: list[str] = []
    for ln in lines:
        if kept and ln and not ln.startswith((" ", "\t")):
            break
        kept.append(ln)
    return prompt + "\n".join(kept) + "\n"


def _extract_mbpp_solution(completion: str) -> str:
    """Extract Python solution from official lm-eval MBPP [BEGIN]...[DONE] completion."""
    comp = completion
    if "[DONE]" in comp:
        comp = comp.split("[DONE]", 1)[0]
    if "[BEGIN]" in comp:
        comp = comp.split("[BEGIN]", 1)[1]
    if "```" in comp:
        m = re.search(r"```(?:python)?\s*\n([\s\S]*?)(?:```|$)", comp)
        if m:
            comp = m.group(1)
    lines = comp.splitlines()
    kept: list[str] = []
    saw_def = False
    for ln in lines:
        if saw_def and (
            ln.startswith("You are an expert")
            or ln.startswith("assert ")
            or ln.startswith("if __name__")
            or ln.startswith("print(")
        ):
            break
        if ln.startswith("def "):
            saw_def = True
        kept.append(ln)
    return "\n".join(kept).strip() + "\n"


def _run_python_test(code: str, timeout_s: float = 3.0) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode == 0:
            return True, ""
        msg = (proc.stderr or proc.stdout).strip().splitlines()
        return False, (msg[-1] if msg else f"exit={proc.returncode}")[:160]
    except subprocess.TimeoutExpired:
        return False, f"timeout>{timeout_s}s"
    except Exception as exc:
        return False, str(exc)[:160]


@torch.no_grad()
def eval_humaneval(
    model: DeepKediForCausalLM,
    tok: DeepKediTokenizer,
    device: torch.device,
    dtype_name: str = "bf16",
    max_new_tokens: int = 256,
    max_tasks: int | None = None,
) -> dict[str, Any]:
    """Evaluate greedy Pass@1 on OpenAI HumanEval (openai/openai_humaneval, 164 Python tasks)."""
    ds = load_dataset("openai/openai_humaneval", split="test")
    rows = list(ds)[:max_tasks] if max_tasks else list(ds)
    stop_ids = {tok.eos_id, tok.im_end_id}
    passed = 0
    details: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for idx, row in enumerate(rows):
        prompt = row["prompt"]
        p_ids = tok.encode(prompt, add_special_tokens=False)
        x = torch.tensor([p_ids], dtype=torch.long, device=device)
        with get_autocast_ctx(dtype_name, device):
            gen = model.generate(x, max_new_tokens=max_new_tokens, temperature=0.0, stop_token_ids=stop_ids)
        comp = tok.decode(gen[0, len(p_ids) :].tolist(), skip_special_tokens=True)
        func_code = _extract_python_func(prompt, comp)
        full_test = f"{func_code}\n{row['test']}\ncheck({row['entry_point']})\n"
        ok, err = _run_python_test(full_test, timeout_s=3.0)
        if ok:
            passed += 1
        details.append(
            {
                "task_id": row["task_id"],
                "entry_point": row["entry_point"],
                "passed": ok,
                "error": err,
            }
        )
        if (idx + 1) % max(1, len(rows) // 4) == 0 or (idx + 1) == len(rows):
            print(
                f"    [HumanEval] {idx + 1:3d}/{len(rows)} | pass@1={passed / (idx + 1):6.2%} ({passed}/{idx + 1}) | {time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    n = max(len(rows), 1)
    p1 = passed / n
    se = math.sqrt(p1 * (1.0 - p1) / n)
    elapsed = time.perf_counter() - t0
    print(
        f"  [HumanEval     ] pass@1={p1:6.2%} +/- {se:4.2%} ({passed}/{n}) | {elapsed:.1f}s",
        flush=True,
    )
    return {
        "name": "HumanEval",
        "passed": passed,
        "total": len(rows),
        "pass_at_1": round(p1, 4),
        "se": round(se, 4),
        "max_new_tokens": max_new_tokens,
        "seconds": round(elapsed, 1),
        "details": details,
    }


@torch.no_grad()
def eval_mbpp(
    model: DeepKediForCausalLM,
    tok: DeepKediTokenizer,
    device: torch.device,
    dtype_name: str = "bf16",
    max_new_tokens: int = 256,
    n_shots: int = 3,
    max_tasks: int | None = None,
) -> dict[str, Any]:
    """Evaluate 3-shot greedy Pass@1 on MBPP-Sanitized (google-research-datasets/mbpp, 257 test tasks)."""
    prompt_ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="prompt")
    test_ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    shots = list(prompt_ds)[:n_shots]
    rows = list(test_ds)[:max_tasks] if max_tasks else list(test_ds)

    # Official lm-evaluation-harness MBPP 3-shot prompt format (Austin et al. 2021)
    def _fmt_mbpp_task(row: dict[str, Any], include_solution: bool = False) -> str:
        tests_block = "\n".join(row["test_list"])
        s = (
            f"You are an expert Python programmer, and here is your task: {row['prompt'].strip()} "
            f"Your code should pass these tests:\n\n{tests_block}\n[BEGIN]\n"
        )
        if include_solution:
            s += f"{row['code'].strip()}\n[DONE]\n\n"
        return s

    few_shot_prefix = "".join(_fmt_mbpp_task(ex, include_solution=True) for ex in shots)

    stop_ids = {tok.eos_id, tok.im_end_id}
    max_prompt_tok = max(256, model.cfg.max_seq_len - max_new_tokens - 16)
    passed = 0
    details: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for idx, row in enumerate(rows):
        full_prompt = few_shot_prefix + _fmt_mbpp_task(row, include_solution=False)
        p_ids = tok.encode(full_prompt, add_special_tokens=False)
        if len(p_ids) > max_prompt_tok:
            p_ids = p_ids[-max_prompt_tok:]
        x = torch.tensor([p_ids], dtype=torch.long, device=device)
        with get_autocast_ctx(dtype_name, device):
            gen = model.generate(x, max_new_tokens=max_new_tokens, temperature=0.0, stop_token_ids=stop_ids)
        comp = tok.decode(gen[0, len(p_ids) :].tolist(), skip_special_tokens=True)
        sol_code = _extract_mbpp_solution(comp)
        imports_str = "\n".join(row.get("test_imports") or [])
        tests_str = "\n".join(row["test_list"])
        full_test = f"{imports_str}\n{sol_code}\n{tests_str}\n"
        ok, err = _run_python_test(full_test, timeout_s=3.0)
        if ok:
            passed += 1
        details.append({"task_id": row["task_id"], "passed": ok, "error": err})
        if (idx + 1) % max(1, len(rows) // 4) == 0 or (idx + 1) == len(rows):
            print(
                f"    [MBPP-3shot] {idx + 1:3d}/{len(rows)} | pass@1={passed / (idx + 1):6.2%} ({passed}/{idx + 1}) | {time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    n = max(len(rows), 1)
    p1 = passed / n
    se = math.sqrt(p1 * (1.0 - p1) / n)
    elapsed = time.perf_counter() - t0
    print(
        f"  [MBPP-Sanitized] pass@1={p1:6.2%} +/- {se:4.2%} ({passed}/{n}, {n_shots}-shot) | {elapsed:.1f}s",
        flush=True,
    )
    return {
        "name": "MBPP-Sanitized",
        "passed": passed,
        "total": len(rows),
        "pass_at_1": round(p1, 4),
        "se": round(se, 4),
        "n_shots": n_shots,
        "max_new_tokens": max_new_tokens,
        "seconds": round(elapsed, 1),
        "details": details,
    }


def eval_code_probes(model: DeepKediForCausalLM, tok: DeepKediTokenizer, device: torch.device) -> dict[str, Any]:
    passed = 0
    details = []
    for probe in CODE_PROBES:
        p_ids = tok.encode(probe["prompt"], add_special_tokens=False)
        x = torch.tensor([p_ids], dtype=torch.long, device=device)
        gen = model.generate(x, max_new_tokens=128, temperature=0.0, stop_token_ids={tok.eos_id, tok.im_end_id})
        comp = tok.decode(gen[0, len(p_ids) :].tolist(), skip_special_tokens=True)
        code = _extract_python_func(probe["prompt"], comp) + "\n" + probe["test"]
        ok = False
        err = ""
        try:
            proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=3)
            ok = proc.returncode == 0
            if not ok:
                err = (proc.stderr or proc.stdout).strip().splitlines()[-1] if (proc.stderr or proc.stdout) else "failed"
        except Exception as exc:
            err = str(exc)
        if ok:
            passed += 1
        details.append({"name": probe["name"], "passed": ok, "error": err, "completion": comp[:320]})
        print(f"  [Code:{probe['name']:14s}] {'PASS' if ok else 'FAIL'} {('(' + err[:60] + ')') if not ok else ''}", flush=True)
    return {"passed": passed, "total": len(CODE_PROBES), "pass_at_1": round(passed / len(CODE_PROBES), 4), "details": details}


def run_qualitative_probes(model: DeepKediForCausalLM, tok: DeepKediTokenizer, device: torch.device) -> dict[str, Any]:
    factual_prompts = [
        "The French Revolution began in",
        "2 + 2 =",
        "7 + 6 =",
        "Photosynthesis is the process by which",
        "The heart pumps",
        "The chemical symbol for gold is",
        "The largest planet in the solar system is",
        "Water boils at",
        "Albert Einstein was",
        "The capital of France is",
    ]
    factual_out: dict[str, list[str]] = {}
    for p in factual_prompts:
        outs = []
        p_ids = tok.encode(p, add_special_tokens=False)
        x = torch.tensor([p_ids], dtype=torch.long, device=device)
        for seed in (101, 202, 303):
            torch.manual_seed(seed)
            gen = model.generate(
                x,
                max_new_tokens=36,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.15,
                stop_token_ids={tok.eos_id, tok.im_end_id},
            )
            outs.append(tok.decode(gen[0, len(p_ids) :].tolist(), skip_special_tokens=True).strip())
        factual_out[p] = outs

    # Longer prose + math + speed check (sampled with rep_penalty=1.15 vs greedy)
    long_prompts = [
        ("General", "The history of artificial intelligence began in the 1950s when"),
        ("Science", "Photosynthesis is the biological process by which plants convert sunlight into chemical energy. Specifically,"),
        ("Math", "Problem: Solve the quadratic equation x^2 - 5x + 6 = 0.\nSolution: Factoring the quadratic expression, we get"),
    ]
    samples = []
    tot_tok = 0
    tot_s = 0.0
    for dom, p in long_prompts:
        p_ids = tok.encode(p, add_special_tokens=False)
        x = torch.tensor([p_ids], dtype=torch.long, device=device)
        torch.manual_seed(42)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen = model.generate(
            x,
            max_new_tokens=96,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.15,
            stop_token_ids={tok.eos_id, tok.im_end_id},
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        tot_tok += gen.size(1) - len(p_ids)
        tot_s += dt
        samples.append(
            {
                "domain": dom,
                "prompt": p,
                "completion": tok.decode(gen[0, len(p_ids) :].tolist(), skip_special_tokens=True),
            }
        )

    speed = {
        "decode_tok_per_s": round(tot_tok / max(tot_s, 1e-6), 1),
        "peak_vram_mb": round(peak_vram_mb(), 1),
    }
    return {"factual_3seed": factual_out, "long_samples": samples, "speed": speed}


def main() -> None:
    parser = argparse.ArgumentParser(description="Full release benchmark suite for DeepKedi base models.")
    parser.add_argument("--checkpoint-dir", type=str, required=True)
    parser.add_argument("--tokenizer-dir", type=str, required=True)
    parser.add_argument("--val-dir", type=str, default="data/deepkedi_mix4/stage2")
    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument("--dtype", type=str, default="bf16")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--mmlu-letter-batch", type=int, default=16)
    parser.add_argument("--resume", action="store_true", help="Skip sections already present in --output-json.")
    parser.add_argument("--skip-mmlu", action="store_true", help="Skip 57-subject MMLU (faster zero-shot+code eval).")
    parser.add_argument("--mmlu-cloze-only", action="store_true", help="Run 0-shot MMLU Cloze only (skip slow 5-shot Letter).")
    parser.add_argument("--run-humaneval", action="store_true", help="Run OpenAI HumanEval (164 tasks, greedy Pass@1).")
    parser.add_argument("--run-mbpp", action="store_true", help="Run MBPP-Sanitized (257 tasks, 3-shot greedy Pass@1).")
    parser.add_argument("--code-max-tasks", type=int, default=None, help="Optional cap on HumanEval/MBPP task count.")
    parser.add_argument("--code-max-tokens", type=int, default=256, help="Max generated tokens per HumanEval/MBPP task.")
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

    params = model.count_parameters()
    print(
        f"Loaded {model.cfg.name} ({params['total']/1e6:.2f}M tot / "
        f"{params['active_total_per_token']/1e6:.2f}M act / "
        f"{params['active_non_embedding_per_token']/1e6:.2f}M act non-emb) on {device}",
        flush=True,
    )

    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if args.resume and out_p.exists():
        report = json.loads(out_p.read_text(encoding="utf-8"))
        print(f"Resuming existing report from {out_p} (keys: {list(report.keys())})", flush=True)
    else:
        report = {
            "checkpoint": args.checkpoint_dir,
            "model": model.cfg.name,
            "params": params,
            "kv_cache_bytes_per_token_bf16": model.kv_cache_bytes_per_token(bytes_per_elem=2),
        }

    def _save() -> None:
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # 1. MoE routing audit on held-out Stage 2 val shards
    if "moe_audit" not in report:
        print("\n=== 1. MoE Routing Audit ===", flush=True)
        report["moe_audit"] = audit_moe_routing_on_val(model, Path(args.val_dir), device, args.dtype)
        _save()

    # 2. Live Python Code Execution
    if "code_probes" not in report:
        print("\n=== 2. Live Python Code Execution (Pass@1, Greedy) ===", flush=True)
        report["code_probes"] = eval_code_probes(model, tok, device)
        print(
            f"  Code Pass@1: {report['code_probes']['passed']}/{report['code_probes']['total']} ({report['code_probes']['pass_at_1']:.1%})",
            flush=True,
        )
        _save()

    # 3. Qualitative factual / prose probes & decode speed
    if "qualitative" not in report:
        print("\n=== 3. Qualitative Probes & Local Decode Speed ===", flush=True)
        report["qualitative"] = run_qualitative_probes(model, tok, device)
        print(
            f"  Decode speed: {report['qualitative']['speed']['decode_tok_per_s']} tok/s | Peak VRAM: {report['qualitative']['speed']['peak_vram_mb']} MB",
            flush=True,
        )
        _save()

    # 4. Zero-Shot Full Official Splits (SciQ, ARC-Easy, ARC-Challenge, HellaSwag)
    print("\n=== 4. Zero-Shot Benchmarks (Full Official Splits) ===", flush=True)
    mc_results: list[dict[str, Any]] = list(report.get("zero_shot", []))
    done_mc = {r["name"] for r in mc_results}

    if "SciQ" not in done_mc:
        sciq_ds = load_dataset("allenai/sciq", split="test")
        sciq_items = []
        for row in sciq_ds:
            sup = row["support"].strip()
            ctx = f"{sup}\nQuestion: {row['question']}\nAnswer:" if sup else f"Question: {row['question']}\nAnswer:"
            choices = [row["correct_answer"], row["distractor1"], row["distractor2"], row["distractor3"]]
            sciq_items.append((ctx, choices, 0))
        mc_results.append(eval_mc_full(model, tok, sciq_items, device, args.dtype, "SciQ", batch_size=args.batch_size))
        report["zero_shot"] = mc_results
        _save()

    if "ARC-Easy" not in done_mc:
        arc_e_ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
        arc_e_items = []
        for row in arc_e_ds:
            labels, texts = row["choices"]["label"], row["choices"]["text"]
            if row["answerKey"] in labels:
                arc_e_items.append((f"Question: {row['question']}\nAnswer:", texts, labels.index(row["answerKey"])))
        mc_results.append(eval_mc_full(model, tok, arc_e_items, device, args.dtype, "ARC-Easy", batch_size=args.batch_size))
        report["zero_shot"] = mc_results
        _save()

    if "ARC-Challenge" not in done_mc:
        arc_c_ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        arc_c_items = []
        for row in arc_c_ds:
            labels, texts = row["choices"]["label"], row["choices"]["text"]
            if row["answerKey"] in labels:
                arc_c_items.append((f"Question: {row['question']}\nAnswer:", texts, labels.index(row["answerKey"])))
        mc_results.append(eval_mc_full(model, tok, arc_c_items, device, args.dtype, "ARC-Challenge", batch_size=args.batch_size))
        report["zero_shot"] = mc_results
        _save()

    if "HellaSwag" not in done_mc:
        hs_ds = load_dataset("Rowan/hellaswag", split="validation")
        hs_items = []
        for row in hs_ds:
            if row["label"] in {"0", "1", "2", "3"}:
                ctx = _clean_hellaswag(f"{row['activity_label']}: {row['ctx_a']} {row['ctx_b'].capitalize()}")
                endings = [_clean_hellaswag(e) for e in row["endings"]]
                hs_items.append((ctx, endings, int(row["label"])))
        mc_results.append(eval_mc_full(model, tok, hs_items, device, args.dtype, "HellaSwag", batch_size=args.batch_size))
        report["zero_shot"] = mc_results
        _save()

    if "PIQA" not in done_mc:
        piqa_ds = load_dataset("baber/piqa", split="validation")
        piqa_items = [
            (f"Question: {row['goal']}\nAnswer:", [row["sol1"], row["sol2"]], int(row["label"]))
            for row in piqa_ds
            if int(row["label"]) in {0, 1}
        ]
        mc_results.append(eval_mc_full(model, tok, piqa_items, device, args.dtype, "PIQA", batch_size=args.batch_size))
        report["zero_shot"] = mc_results
        _save()

    if "ArithMark-3.0" not in done_mc:
        am3_ds = load_dataset("AxiomicLabs/Arithmark-3.0", split="train")
        am3_items = [
            (row["ctx"], list(row["endings"]), int(row["label"]))
            for row in am3_ds
            if str(row["label"]).isdigit()
        ]
        mc_results.append(
            eval_mc_full(
                model, tok, am3_items, device, args.dtype, "ArithMark-3.0", batch_size=args.batch_size, norm_mode="token"
            )
        )
        report["zero_shot"] = mc_results
        _save()

    # Compute exact Open SLM Leaderboard Intelligence Index (AxiomicLabs/Open_SLM_Leaderboard)
    by_name = {r["name"]: r for r in mc_results}
    def _norm_chance(pct: float, chance: float) -> float:
        return ((pct - chance) / (100.0 - chance)) * 100.0

    comps: list[float] = []
    if "HellaSwag" in by_name:
        comps.append(_norm_chance(by_name["HellaSwag"]["acc_norm"] * 100.0, 25.0))
    if "ARC-Easy" in by_name or "ARC-Challenge" in by_name:
        ae = by_name["ARC-Easy"]["acc_norm"] * 100.0 if "ARC-Easy" in by_name else None
        ac = by_name["ARC-Challenge"]["acc_norm"] * 100.0 if "ARC-Challenge" in by_name else None
        arc_comb = (ae + ac) / 2.0 if (ae is not None and ac is not None) else (ae if ae is not None else ac)
        comps.append(_norm_chance(arc_comb, 25.0))
    if "PIQA" in by_name:
        comps.append(_norm_chance(by_name["PIQA"]["acc_norm"] * 100.0, 50.0))
    if len(comps) >= 2:
        ii_3 = sum(comps) / len(comps)
        slm_idx: dict[str, Any] = {
            "intelligence_index_no_am4": round(ii_3, 2),
            "components": {
                "hellaswag_norm": round(by_name["HellaSwag"]["acc_norm"] * 100.0, 2) if "HellaSwag" in by_name else None,
                "arc_easy_norm": round(by_name["ARC-Easy"]["acc_norm"] * 100.0, 2) if "ARC-Easy" in by_name else None,
                "arc_challenge_norm": round(by_name["ARC-Challenge"]["acc_norm"] * 100.0, 2) if "ARC-Challenge" in by_name else None,
                "piqa_norm": round(by_name["PIQA"]["acc_norm"] * 100.0, 2) if "PIQA" in by_name else None,
                "arithmark3_tok_norm": round(by_name["ArithMark-3.0"]["acc_norm"] * 100.0, 2) if "ArithMark-3.0" in by_name else None,
            },
        }
        if "ArithMark-3.0" in by_name:
            am3_n = _norm_chance(by_name["ArithMark-3.0"]["acc_norm"] * 100.0, 25.0)
            slm_idx["intelligence_index_am3_proxy"] = round((sum(comps) + 0.75 * am3_n) / (len(comps) + 0.75), 2)
        report["open_slm_leaderboard"] = slm_idx
        print(
            f"  [Open SLM II  ] 3-comp (HS+ARC+PIQA)={slm_idx['intelligence_index_no_am4']:.2f}"
            + (f" | w/ AM3-proxy={slm_idx['intelligence_index_am3_proxy']:.2f}" if "intelligence_index_am3_proxy" in slm_idx else ""),
            flush=True,
        )
        _save()

    # 5. MMLU Full Official Test Split (14,042 questions: Cloze + 5-shot Letter)
    if not args.skip_mmlu and "mmlu" not in report:
        print("\n=== 5. MMLU Full Test Split (57 Subjects, Cloze + 5-Shot Letter) ===", flush=True)
        report["mmlu"] = eval_mmlu_full(
            model,
            tok,
            device,
            args.dtype,
            batch_size_cloze=args.batch_size,
            batch_size_letter=args.mmlu_letter_batch,
            cloze_only=args.mmlu_cloze_only,
        )
        _save()

    # 6. Industry Code Generation Benchmarks (HumanEval 164 + MBPP-Sanitized 257)
    if args.run_humaneval and "humaneval" not in report:
        print("\n=== 6a. OpenAI HumanEval (Greedy Pass@1) ===", flush=True)
        report["humaneval"] = eval_humaneval(
            model,
            tok,
            device,
            dtype_name=args.dtype,
            max_new_tokens=args.code_max_tokens,
            max_tasks=args.code_max_tasks,
        )
        _save()

    if args.run_mbpp and "mbpp" not in report:
        print("\n=== 6b. MBPP-Sanitized (3-Shot Greedy Pass@1) ===", flush=True)
        report["mbpp"] = eval_mbpp(
            model,
            tok,
            device,
            dtype_name=args.dtype,
            max_new_tokens=args.code_max_tokens,
            max_tasks=args.code_max_tasks,
        )
        _save()

    print(f"\nSaved complete release benchmark report to {out_p}", flush=True)


if __name__ == "__main__":
    main()
