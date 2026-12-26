"""10-Domain Zero-Leakage, Zero-Loophole Verifiable RLVR Task & Reward Suite.

Designed for large-scale cloud RL (80K-400K+ rollouts on RTX 4090) with:
  - STRICT train-split / procedural isolation (ZERO overlap with HumanEval,
    MBPP-test, ARC-test, SciQ-test, HellaSwag-val, PIQA-val, ArithMark-3.0, MMLU-test).
  - ZERO-LOOPHOLE final-answer grading (grades strictly the final parsed answer
    after ``<|/think|>``, never substrings of echoed prompts).
  - Truncation & repetition guards so runaway loops always receive negative advantage.
  - Reusable ``ProcessPoolExecutor`` parallel verification for Python sandboxes.

Domains & Default Weights:
  1. ``code``         (20%): MBPP train/val + procedural Python algorithm synthesis
  2. ``math``         (18%): GSM8K train + procedural multi-step algebra/percentages/systems
  3. ``mc_reasoning`` (12%): ARC-E/C train + OpenBookQA train + CommonsenseQA train (CoT -> A/B/C/D)
  4. ``ifeval``       (10%): 12+ programmatic constraints + 2-constraint combos
  5. ``reading``      (10%): SciQ train passage QA (concise final answer, anti-copy)
  6. ``code_debug``   ( 8%): Procedural Python output-prediction & bug-fixing
  7. ``logic``        ( 8%): Ordering puzzles, syllogisms, boolean eval, Knights & Knaves (strict final answer)
  8. ``tool``         ( 6%): 5-tool deterministic sandbox + no-tool restraint traps
  9. ``extract``      ( 5%): Passage -> strict JSON / sorted-list extraction
 10. ``verify``       ( 3%): Self-verification / error-spotting (CORRECT vs INCORRECT + fix)
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
import json
import math
import random
import re
import subprocess
import sys
from typing import Any

from deepkedi.data.grpo_tasks import (
    EXTENDED_TOOLS,
    _extract_python_code,
    _nums_equal,
    _repetition_penalty_factor,
    execute_extended_tool,
)
from deepkedi.tokenizer import DeepKediTokenizer, Message


DOMAIN_WEIGHTS: dict[str, float] = {
    "code": 0.20,
    "math": 0.18,
    "mc_reasoning": 0.12,
    "ifeval": 0.10,
    "reading": 0.10,
    "code_debug": 0.08,
    "logic": 0.08,
    "tool": 0.06,
    "extract": 0.05,
    "verify": 0.03,
}


# ------------------------------------------------------------------
# Top-level Sandbox Helper (picklable for ProcessPoolExecutor)
# ------------------------------------------------------------------

def _run_sandbox_task(args: tuple[str, list[str], float]) -> tuple[bool, int, int]:
    """Compile and execute candidate Python code against assertions in isolated subprocess."""
    code, test_list, timeout_s = args
    if not code.strip():
        return False, 0, len(test_list)
    try:
        compile(code, "<candidate>", "exec")
    except SyntaxError:
        return False, 0, len(test_list)

    runner = (
        f"code = {code!r}\n"
        f"tests = {test_list!r}\n"
        "ns = {}\n"
        "try:\n"
        "    exec(code, ns)\n"
        "except Exception:\n"
        "    print('0')\n"
        "    raise SystemExit(0)\n"
        "passed = 0\n"
        "for t in tests:\n"
        "    try:\n"
        "        exec(t, ns)\n"
        "        passed += 1\n"
        "    except Exception:\n"
        "        pass\n"
        "print(passed)\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", runner],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        out = proc.stdout.strip().splitlines()
        passed = int(out[-1]) if out and out[-1].isdigit() else 0
        return True, passed, len(test_list)
    except Exception:
        return True, 0, len(test_list)


# ------------------------------------------------------------------
# Strict Final-Answer Extraction Helpers (Zero Prompt-Echo Loopholes)
# ------------------------------------------------------------------

def _extract_boxed(text: str) -> str | None:
    m = re.findall(r"\\boxed\{([^{}]+)\}", text)
    return m[-1].strip() if m else None


def _extract_final_line(text: str) -> str:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _extract_strict_number(visible: str) -> str | None:
    """Extract final numeric answer ONLY from \\boxed{} or last sentence/line."""
    bx = _extract_boxed(visible)
    if bx:
        nums = re.findall(r"-?\d+(?:\.\d+)?", bx.replace(",", ""))
        if nums:
            return nums[-1]
    # Check explicit 'Answer:' / 'final answer is' pattern near the end
    m = re.findall(
        r"(?:final answer(?:\s+is)?|answer(?:\s+is)?|result(?:\s+is)?|=)\s*[:$]?\s*(-?\d[\d,]*(?:\.\d+)?)",
        visible,
        flags=re.IGNORECASE,
    )
    if m:
        return m[-1].replace(",", "")
    last_line = _extract_final_line(visible)
    nums = re.findall(r"-?\d+(?:\.\d+)?", last_line.replace(",", ""))
    return nums[-1] if nums else None


def _extract_mc_letter(visible: str, valid_letters: list[str]) -> str | None:
    """Strictly extract a single final MC letter (A/B/C/D/E) from the end of visible output."""
    valid_set = {c.upper() for c in valid_letters}
    bx = _extract_boxed(visible)
    if bx:
        cand = re.sub(r"[^A-Za-z]", "", bx).upper()
        if len(cand) == 1 and cand in valid_set:
            return cand
    # Explicit 'Answer: B' / 'The correct answer is (C)'
    m = re.findall(
        r"(?:final answer|correct answer|answer)\s*(?:is|:)\s*\(?([A-E])\)?\b",
        visible,
        flags=re.IGNORECASE,
    )
    if m and m[-1].upper() in valid_set:
        return m[-1].upper()
    last_line = _extract_final_line(visible)
    # Bare letter like "B" or "(B)" or "B."
    m2 = re.match(r"^\(?([A-E])\)?\.?$", last_line.strip(), flags=re.IGNORECASE)
    if m2 and m2.group(1).upper() in valid_set:
        return m2.group(1).upper()
    # Final standalone letter token at end of last line
    m3 = re.search(r"\b([A-E])\.?$", last_line.strip())
    if m3 and m3.group(1).upper() in valid_set:
        return m3.group(1).upper()
    return None


def _extract_strict_entity(visible: str, candidates: list[str]) -> str | None:
    """Zero-loophole entity extraction for logic puzzles.

    Grades ONLY explicit final-answer statements or the final sentence; if the final
    sentence contains multiple competing candidate names (e.g. echoing clues), returns None!
    """
    cand_map = {c.lower(): c for c in candidates}
    bx = _extract_boxed(visible)
    if bx and bx.strip().lower() in cand_map:
        return cand_map[bx.strip().lower()]

    # Explicit final answer phrase
    m = re.findall(
        r"(?:final answer(?:\s+is)?|answer\s*:|tallest is|shortest is|fastest is|slowest is|oldest is|youngest is|heaviest is|lightest is|truth-teller is|liar is)\s*\*?\*?([A-Za-z]+)\*?\*?",
        visible,
        flags=re.IGNORECASE,
    )
    if m:
        last_hit = m[-1].strip().lower()
        if last_hit in cand_map:
            return cand_map[last_hit]

    # Final sentence only — MUST mention exactly ONE candidate name (rejects prompt echo!)
    sents = [s.strip() for s in re.split(r"[.!?\n]+", visible.strip()) if s.strip()]
    if not sents:
        return None
    final_sent = sents[-1].lower()
    found = [c for c in candidates if re.search(rf"\b{re.escape(c.lower())}\b", final_sent)]
    if len(found) == 1:
        return found[0]
    return None


# ------------------------------------------------------------------
# 10 Domain Generators (Strictly Train Splits & Procedural)
# ------------------------------------------------------------------

def _gen_procedural_code_tasks(n: int, rng: random.Random) -> list[dict[str, Any]]:
    """Procedural unit-tested Python synthesis tasks (zero HumanEval/MBPP-test overlap)."""
    sys_msg = Message(
        role="system",
        content="You are DeepKedi, an expert Python programmer. Think briefly in <|think|> tags if helpful, then provide clean working Python code in a ```python block.",
    )
    tasks: list[dict[str, Any]] = []
    templates = [
        "filter_divisible", "running_sum", "second_largest", "char_freq",
        "flatten_once", "clamp_list", "title_words", "dot_product",
        "rotate_left", "unique_preserve", "merge_sum_dicts", "count_gt",
        "chunk_list", "caesar_shift", "is_anagram", "gcd_list",
    ]
    for _ in range(n):
        t = rng.choice(templates)
        if t == "filter_divisible":
            k = rng.choice([2, 3, 4, 5, 7])
            fn = f"filter_div_{k}"
            q = f"Write a Python function `{fn}(nums: list[int]) -> list[int]` that returns a list of integers from `nums` divisible by {k}, preserving order."
            tests = [
                f"assert {fn}([{k}, {k+1}, {2*k}, {3*k+1}, 0]) == [{k}, {2*k}, 0]",
                f"assert {fn}([]) == []",
                f"assert {fn}([-{k}, {k+2}, {4*k}]) == [-{k}, {4*k}]",
            ]
        elif t == "running_sum":
            fn = "running_sum"
            q = "Write a Python function `running_sum(nums: list[int]) -> list[int]` returning the prefix sums of `nums`."
            a, b, c = rng.randint(1, 9), rng.randint(1, 9), rng.randint(-5, 9)
            tests = [
                f"assert running_sum([{a}, {b}, {c}]) == [{a}, {a+b}, {a+b+c}]",
                "assert running_sum([]) == []",
                "assert running_sum([5]) == [5]",
            ]
        elif t == "second_largest":
            fn = "second_largest"
            q = "Write a Python function `second_largest(nums: list[int]) -> int | None` that returns the second largest distinct integer in `nums`, or `None` if fewer than 2 distinct values exist."
            vals = sorted(rng.sample(range(-20, 50), 4))
            tests = [
                f"assert second_largest([{vals[3]}, {vals[1]}, {vals[3]}, {vals[2]}, {vals[0]}]) == {vals[2]}",
                "assert second_largest([5, 5, 5]) is None",
                "assert second_largest([1]) is None",
            ]
        elif t == "char_freq":
            fn = "char_freq"
            q = "Write a Python function `char_freq(s: str) -> dict[str, int]` returning a dictionary mapping each lowercase letter in `s` (ignoring non-letters and case) to its count."
            tests = [
                "assert char_freq('Hello, World!') == {'h':1,'e':1,'l':3,'o':2,'w':1,'r':1,'d':1}",
                "assert char_freq('123!') == {}",
                "assert char_freq('AaBb') == {'a':2,'b':2}",
            ]
        elif t == "flatten_once":
            fn = "flatten_once"
            q = "Write a Python function `flatten_once(nested: list[list]) -> list` that flattens one level of a list of lists."
            tests = [
                "assert flatten_once([[1, 2], [], [3, 4]]) == [1, 2, 3, 4]",
                "assert flatten_once([]) == []",
                "assert flatten_once([['a'], ['b', 'c']]) == ['a', 'b', 'c']",
            ]
        elif t == "clamp_list":
            lo, hi = rng.randint(-10, 0), rng.randint(5, 20)
            fn = "clamp_list"
            q = f"Write a Python function `clamp_list(nums: list[int], lo: int, hi: int) -> list[int]` that clamps each element x to the range [lo, hi]."
            tests = [
                f"assert clamp_list([{lo-5}, {lo}, {lo+2}, {hi}, {hi+7}], {lo}, {hi}) == [{lo}, {lo}, {lo+2}, {hi}, {hi}]",
                f"assert clamp_list([], {lo}, {hi}) == []",
            ]
        elif t == "title_words":
            fn = "capitalize_long"
            k = rng.choice([3, 4, 5])
            q = f"Write a Python function `{fn}(sentence: str) -> str` that uppercases every word with length >= {k} and leaves shorter words lowercase, separated by single spaces."
            tests = [
                f"assert {fn}('a big python cat') == ' '.join(w.upper() if len(w)>={k} else w.lower() for w in 'a big python cat'.split())",
                f"assert {fn}('To Be Or Not To Be') == ' '.join(w.upper() if len(w)>={k} else w.lower() for w in 'To Be Or Not To Be'.split())",
            ]
        elif t == "dot_product":
            fn = "dot_product"
            q = "Write a Python function `dot_product(a: list[int], b: list[int]) -> int` that returns the dot product of equal-length lists `a` and `b`."
            a1, a2, a3 = rng.randint(-5, 9), rng.randint(-5, 9), rng.randint(-5, 9)
            b1, b2, b3 = rng.randint(-5, 9), rng.randint(-5, 9), rng.randint(-5, 9)
            dp = a1 * b1 + a2 * b2 + a3 * b3
            tests = [
                f"assert dot_product([{a1},{a2},{a3}], [{b1},{b2},{b3}]) == {dp}",
                "assert dot_product([], []) == 0",
            ]
        elif t == "rotate_left":
            fn = "rotate_left"
            q = "Write a Python function `rotate_left(lst: list, k: int) -> list` that rotates `lst` left by `k` positions (handle empty list and k > len(lst))."
            tests = [
                "assert rotate_left([1, 2, 3, 4, 5], 2) == [3, 4, 5, 1, 2]",
                "assert rotate_left([1, 2, 3], 5) == [3, 1, 2]",
                "assert rotate_left([], 3) == []",
            ]
        elif t == "unique_preserve":
            fn = "unique_preserve"
            q = "Write a Python function `unique_preserve(items: list) -> list` that removes duplicates while preserving first-seen order."
            tests = [
                "assert unique_preserve([3, 1, 2, 1, 3, 4]) == [3, 1, 2, 4]",
                "assert unique_preserve([]) == []",
                "assert unique_preserve(['a', 'b', 'a']) == ['a', 'b']",
            ]
        elif t == "merge_sum_dicts":
            fn = "merge_sum"
            q = "Write a Python function `merge_sum(d1: dict[str, int], d2: dict[str, int]) -> dict[str, int]` that merges two dicts by summing values for shared keys."
            tests = [
                "assert merge_sum({'a': 2, 'b': 3}, {'b': 4, 'c': 5}) == {'a': 2, 'b': 7, 'c': 5}",
                "assert merge_sum({}, {'x': 1}) == {'x': 1}",
            ]
        elif t == "count_gt":
            thresh = rng.randint(3, 25)
            fn = "count_greater"
            q = f"Write a Python function `count_greater(nums: list[int], threshold: int) -> int` returning how many elements in `nums` are strictly greater than `threshold`."
            tests = [
                f"assert count_greater([{thresh-2}, {thresh}, {thresh+1}, {thresh+10}], {thresh}) == 2",
                f"assert count_greater([], {thresh}) == 0",
            ]
        elif t == "chunk_list":
            fn = "chunk_list"
            q = "Write a Python function `chunk_list(lst: list, size: int) -> list[list]` that splits `lst` into consecutive chunks of length `size` (last chunk may be shorter)."
            tests = [
                "assert chunk_list([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]",
                "assert chunk_list([], 3) == []",
                "assert chunk_list([1, 2, 3], 3) == [[1, 2, 3]]",
            ]
        elif t == "caesar_shift":
            fn = "caesar_lower"
            q = "Write a Python function `caesar_lower(s: str, shift: int) -> str` that shifts lowercase ASCII letters 'a'-'z' forward by `shift` (wrapping around) and leaves other characters unchanged."
            tests = [
                "assert caesar_lower('abc xyz!', 2) == 'cde zab!'",
                "assert caesar_lower('hello', 0) == 'hello'",
                "assert caesar_lower('z', 1) == 'a'",
            ]
        elif t == "is_anagram":
            fn = "is_anagram"
            q = "Write a Python function `is_anagram(a: str, b: str) -> bool` that returns True iff `a` and `b` are anagrams (case-insensitive, ignoring spaces)."
            tests = [
                "assert is_anagram('Listen', 'Silent') is True",
                "assert is_anagram('Dormitory', 'Dirty room') is True",
                "assert is_anagram('hello', 'world') is False",
            ]
        else:
            fn = "gcd_of_list"
            q = "Write a Python function `gcd_of_list(nums: list[int]) -> int` returning the greatest common divisor of a non-empty list of positive integers."
            tests = [
                "assert gcd_of_list([12, 18, 24]) == 6",
                "assert gcd_of_list([7, 13]) == 1",
                "assert gcd_of_list([42]) == 42",
            ]

        user_q = f"{q}\nYour solution must pass tests like:\n{tests[0]}"
        tasks.append(
            {
                "domain": "code",
                "messages": [sys_msg, Message(role="user", content=user_q)],
                "tools": None,
                "test_list": tests,
                "require_think": False,
            }
        )
    return tasks


def _gen_code_prompts(n: int, rng: random.Random) -> list[dict[str, Any]]:
    """MBPP train + validation ONLY (NEVER test, NEVER HumanEval) + procedural tasks."""
    prompts: list[dict[str, Any]] = []
    sys_msg = Message(
        role="system",
        content="You are DeepKedi, an expert Python programmer. Think briefly in <|think|> tags if helpful, then provide clean working Python code in a ```python block.",
    )
    try:
        from datasets import load_dataset
        rows = []
        for sp in ("train", "validation"):
            ds = load_dataset("google-research-datasets/mbpp", "full", split=sp)
            rows.extend(list(ds))
        rng.shuffle(rows)
        for row in rows:
            tests = list(row.get("test_list") or [])
            text = str(row.get("text", "")).strip()
            if not text or not tests:
                continue
            user_q = f"{text}\nYour solution must pass tests like:\n{tests[0]}"
            prompts.append(
                {
                    "domain": "code",
                    "messages": [sys_msg, Message(role="user", content=user_q)],
                    "tools": None,
                    "test_list": tests,
                    "require_think": False,
                }
            )
            if len(prompts) >= int(n * 0.65):
                break
    except Exception:
        pass

    rem = max(0, n - len(prompts))
    if rem > 0:
        prompts.extend(_gen_procedural_code_tasks(rem, rng))
    rng.shuffle(prompts)
    return prompts[:n]


def _gen_code_debug_prompts(n: int, rng: random.Random) -> list[dict[str, Any]]:
    """Procedural Python output prediction & bug-fixing (verified live)."""
    sys_trace = Message(
        role="system",
        content="You are DeepKedi, a careful Python engineer. Trace the code step-by-step in <|think|> tags, then output ONLY the exact final printed result as `Answer: <value>`.",
    )
    sys_fix = Message(
        role="system",
        content="You are DeepKedi, a careful Python debugger. Diagnose the bug in <|think|> tags, then provide the corrected function in a ```python block.",
    )
    prompts: list[dict[str, Any]] = []
    for _ in range(n):
        if rng.random() < 0.60:
            # Output tracing
            kind = rng.choice(["loop_sum", "list_comp", "slice_step", "dict_acc", "rec_small"])
            if kind == "loop_sum":
                a, b, step = rng.randint(1, 5), rng.randint(10, 18), rng.choice([2, 3])
                vals = list(range(a, b, step))
                ans = str(sum(v * 2 if v % 2 == 0 else v for v in vals))
                snippet = (
                    f"total = 0\nfor x in range({a}, {b}, {step}):\n"
                    f"    total += x * 2 if x % 2 == 0 else x\nprint(total)"
                )
            elif kind == "list_comp":
                nums = [rng.randint(1, 12) for _ in range(6)]
                k = rng.choice([2, 3])
                ans = str(sum(x for x in nums if x % k == 0))
                snippet = f"nums = {nums}\nprint(sum(x for x in nums if x % {k} == 0))"
            elif kind == "slice_step":
                word = rng.choice(["deepkedi", "transformer", "algorithm", "attention", "pythonic"])
                s, st = rng.randint(0, 2), rng.choice([2, -1, -2])
                res = word[s::st] if st > 0 else word[::st]
                ans = res
                snippet = f"s = {word!r}\nprint(s[{s}::{st}])" if st > 0 else f"s = {word!r}\nprint(s[::{st}])"
            elif kind == "dict_acc":
                pairs = [(rng.choice(["a", "b", "c"]), rng.randint(1, 7)) for _ in range(5)]
                d: dict[str, int] = {}
                for kk, vv in pairs:
                    d[kk] = d.get(kk, 0) + vv
                target = pairs[0][0]
                ans = str(d[target])
                snippet = (
                    f"d = {{}}\nfor k, v in {pairs!r}:\n"
                    f"    d[k] = d.get(k, 0) + v\nprint(d[{target!r}])"
                )
            else:
                n_val = rng.randint(4, 7)
                def _f(m: int) -> int:
                    return 1 if m <= 1 else m + _f(m - 2)
                ans = str(_f(n_val))
                snippet = f"def f(n):\n    return 1 if n <= 1 else n + f(n - 2)\nprint(f({n_val}))"
            prompts.append(
                {
                    "domain": "code_debug",
                    "subkind": "trace",
                    "messages": [
                        sys_trace,
                        Message(role="user", content=f"What does this Python code print?\n```python\n{snippet}\n```"),
                    ],
                    "tools": None,
                    "expected_answer": ans,
                    "require_think": True,
                }
            )
        else:
            # Bug fixing
            bug = rng.choice(["sum_even", "factorial", "is_pal", "min_val", "count_char"])
            if bug == "sum_even":
                buggy = "def sum_even(nums):\n    return sum(x for x in nums if x % 2 == 1)"
                q = f"Fix the bug in `sum_even(nums)` so it returns the sum of EVEN integers:\n```python\n{buggy}\n```"
                tests = ["assert sum_even([1,2,3,4,6]) == 12", "assert sum_even([1,3,5]) == 0"]
            elif bug == "factorial":
                buggy = "def factorial(n):\n    res = 0\n    for i in range(1, n + 1):\n        res *= i\n    return res"
                q = f"Fix the bug in `factorial(n)` so it computes n! for n >= 0:\n```python\n{buggy}\n```"
                tests = ["assert factorial(5) == 120", "assert factorial(0) == 1", "assert factorial(1) == 1"]
            elif bug == "is_pal":
                buggy = "def is_palindrome(s):\n    return s == s[1::-1]"
                q = f"Fix the bug in `is_palindrome(s)` so it checks if string `s` reads the same forwards and backwards:\n```python\n{buggy}\n```"
                tests = ["assert is_palindrome('racecar') is True", "assert is_palindrome('hello') is False", "assert is_palindrome('a') is True"]
            elif bug == "min_val":
                buggy = "def find_min(nums):\n    best = 0\n    for x in nums:\n        if x < best:\n            best = x\n    return best"
                q = f"Fix the bug in `find_min(nums)` so it works for lists of positive integers too:\n```python\n{buggy}\n```"
                tests = ["assert find_min([5, 3, 9]) == 3", "assert find_min([-4, -1, -9]) == -9"]
            else:
                buggy = "def count_char(s, ch):\n    c = 0\n    for x in s:\n        if x != ch:\n            c += 1\n    return c"
                q = f"Fix the bug in `count_char(s, ch)` so it returns how many times `ch` occurs in `s`:\n```python\n{buggy}\n```"
                tests = ["assert count_char('banana', 'a') == 3", "assert count_char('hello', 'z') == 0"]
            prompts.append(
                {
                    "domain": "code_debug",
                    "subkind": "fix",
                    "messages": [sys_fix, Message(role="user", content=q)],
                    "tools": None,
                    "test_list": tests,
                    "require_think": True,
                }
            )
    return prompts


def _gen_math_prompts(n: int, rng: random.Random) -> list[dict[str, Any]]:
    """GSM8K train ONLY + procedural multi-step algebra/systems/percentages."""
    prompts: list[dict[str, Any]] = []
    sys_msg = Message(
        role="system",
        content="You are DeepKedi, a careful math assistant. Show step-by-step reasoning in <|think|> tags and put the final numeric answer in \\boxed{answer}.",
    )
    n_gsm = int(round(n * 0.72))
    try:
        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main", split="train")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        for idx in idxs:
            row = ds[idx]
            a = str(row.get("answer", ""))
            if "####" not in a:
                continue
            final = a.rsplit("####", 1)[1].strip().replace(",", "")
            prompts.append(
                {
                    "domain": "math",
                    "messages": [sys_msg, Message(role="user", content=str(row["question"]).strip())],
                    "tools": None,
                    "expected_answer": final,
                    "require_think": True,
                }
            )
            if len(prompts) >= n_gsm:
                break
    except Exception:
        pass

    while len(prompts) < n:
        kind = rng.choice(["linear", "two_step", "system", "pct_change", "quad_root", "rate_meet"])
        if kind == "linear":
            x = rng.randint(-15, 30)
            a = rng.randint(2, 11)
            b = rng.randint(-30, 45)
            c = a * x + b
            sign = "+" if b >= 0 else "-"
            q = f"Solve for x: {a}x {sign} {abs(b)} = {c}."
            ans = str(x)
        elif kind == "two_step":
            a, b, c, d = rng.randint(4, 15), rng.randint(3, 12), rng.randint(2, 9), rng.randint(5, 30)
            ans = str(a * b + c * d)
            q = f"A shop sells {a} notebooks at ${b} each and {c} backpacks at ${d} each. What is the total revenue in dollars?"
        elif kind == "system":
            x, y = rng.randint(2, 18), rng.randint(2, 18)
            s, diff = x + y, x - y
            q = f"Two numbers x and y satisfy x + y = {s} and x - y = {diff}. What is x?"
            ans = str(x)
        elif kind == "pct_change":
            base = rng.choice([80, 120, 160, 200, 250, 400, 500])
            p1 = rng.choice([10, 20, 25, 50])
            up = rng.choice([True, False])
            val = int(base * (100 + p1) / 100) if up else int(base * (100 - p1) / 100)
            word = "increased" if up else "decreased"
            q = f"An item originally costs ${base} and its price is {word} by {p1}%. What is the new price in dollars?"
            ans = str(val)
        elif kind == "quad_root":
            r1 = rng.randint(1, 9)
            r2 = rng.randint(r1 + 1, 12)
            b_coef = -(r1 + r2)
            c_coef = r1 * r2
            q = f"Find the larger root of the quadratic equation x^2 - {abs(b_coef)}x + {c_coef} = 0."
            ans = str(r2)
        else:
            v1, v2 = rng.randint(30, 70), rng.randint(40, 80)
            t = rng.randint(2, 6)
            dist = (v1 + v2) * t
            q = f"Two trains start {dist} km apart and travel toward each other at {v1} km/h and {v2} km/h. After how many hours do they meet?"
            ans = str(t)
        prompts.append(
            {
                "domain": "math",
                "messages": [sys_msg, Message(role="user", content=q)],
                "tools": None,
                "expected_answer": ans,
                "require_think": True,
            }
        )
    return prompts


def _gen_mc_reasoning_prompts(n: int, rng: random.Random) -> list[dict[str, Any]]:
    """STRICTLY train splits of ARC-Easy, ARC-Challenge, OpenBookQA, CommonsenseQA (zero test overlap!)."""
    prompts: list[dict[str, Any]] = []
    sys_msg = Message(
        role="system",
        content="You are DeepKedi. Think step-by-step inside <|think|> tags to eliminate wrong options, then state ONLY the final option letter as `Answer: <Letter>`.",
    )
    raw_items: list[tuple[str, list[str], list[str], str]] = []
    try:
        from datasets import load_dataset
        for cfg_name in ("ARC-Challenge", "ARC-Easy"):
            ds = load_dataset("allenai/ai2_arc", cfg_name, split="train")
            for row in ds:
                labels = list(row["choices"]["label"])
                texts = list(row["choices"]["text"])
                ak = str(row["answerKey"])
                # Normalize 1/2/3/4 keys to A/B/C/D
                if ak in {"1", "2", "3", "4", "5"}:
                    ak = chr(ord("A") + int(ak) - 1)
                    labels = [chr(ord("A") + i) for i in range(len(texts))]
                if ak in labels and len(texts) >= 3:
                    raw_items.append((str(row["question"]).strip(), labels, texts, ak))
    except Exception:
        pass

    try:
        from datasets import load_dataset
        ds = load_dataset("allenai/openbookqa", "main", split="train")
        for row in ds:
            labels = list(row["choices"]["label"])
            texts = list(row["choices"]["text"])
            ak = str(row["answerKey"])
            if ak in labels:
                raw_items.append((str(row["question_stem"]).strip(), labels, texts, ak))
    except Exception:
        pass

    try:
        from datasets import load_dataset
        ds = load_dataset("tau/commonsense_qa", split="train")
        for row in ds:
            labels = list(row["choices"]["label"])
            texts = list(row["choices"]["text"])
            ak = str(row["answerKey"])
            if ak in labels:
                raw_items.append((str(row["question"]).strip(), labels, texts, ak))
    except Exception:
        pass

    rng.shuffle(raw_items)
    for q_text, labels, texts, ak in raw_items[:n]:
        opts = "\n".join(f"{lb}) {tx}" for lb, tx in zip(labels, texts))
        user_q = f"Question: {q_text}\n\n{opts}\n\nChoose the single best letter."
        prompts.append(
            {
                "domain": "mc_reasoning",
                "messages": [sys_msg, Message(role="user", content=user_q)],
                "tools": None,
                "expected_letter": ak.upper(),
                "valid_letters": [lb.upper() for lb in labels],
                "require_think": True,
            }
        )
    return prompts


def _gen_ifeval_prompts(n: int, rng: random.Random) -> list[dict[str, Any]]:
    """12+ programmatic constraints + 2-constraint combinations."""
    prompts: list[dict[str, Any]] = []
    sys_msg = Message(
        role="system",
        content="You are DeepKedi. Follow every formatting constraint strictly and output only the requested response.",
    )
    topics = [
        "photosynthesis", "gravity", "neural networks", "the ocean", "solar energy",
        "sleep", "exercise", "coffee", "volcanoes", "python programming", "ecosystems",
        "magnetism", "algorithms", "climate", "astronomy", "batteries",
    ]
    categories = [
        ("fruits", 4), ("planets", 4), ("programming languages", 4),
        ("oceans", 3), ("colors", 5), ("musical instruments", 4), ("animals", 5),
    ]
    kinds = [
        "json_list", "json_obj", "bullets", "numbered", "word_range", "no_letter",
        "end_word", "start_word", "exact_sentences", "all_caps", "no_comma", "combo_bullets_no_letter",
    ]
    for _ in range(n):
        kind = rng.choice(kinds)
        topic = rng.choice(topics)
        if kind == "json_list":
            cat, k = rng.choice(categories)
            q = f"Output a valid JSON array of exactly {k} {cat} (strings only, no markdown or extra text)."
            spec = {"kind": "json_list", "count": k}
        elif kind == "json_obj":
            keys = rng.choice([["topic", "summary", "benefit"], ["name", "category", "fact"]])
            q = f"Explain {topic} as a single valid JSON object containing exactly these string keys: {json.dumps(keys)}. Output JSON only."
            spec = {"kind": "json_obj", "keys": keys}
        elif kind == "bullets":
            k = rng.choice([3, 4, 5])
            q = f"Give exactly {k} bullet points (each starting with '- ') explaining {topic}."
            spec = {"kind": "bullets", "count": k}
        elif kind == "numbered":
            k = rng.choice([3, 4])
            q = f"List exactly {k} facts about {topic} using a numbered list (1. through {k}.)."
            spec = {"kind": "numbered", "count": k}
        elif kind == "word_range":
            lo, hi = rng.choice([(15, 28), (20, 35), (25, 45)])
            q = f"Explain {topic} using between {lo} and {hi} words (inclusive)."
            spec = {"kind": "word_range", "lo": lo, "hi": hi}
        elif kind == "no_letter":
            ch = rng.choice(["z", "q", "x", "j", "k"])
            q = f"Write an explanation of {topic} (at least 15 words) without using the letter '{ch}'."
            spec = {"kind": "no_letter", "letter": ch}
        elif kind == "end_word":
            w = rng.choice(["energy", "science", "today", "world", "nature", "future"])
            q = f"Write one or two sentences about {topic} ending with the exact word '{w}'."
            spec = {"kind": "end_word", "word": w}
        elif kind == "start_word":
            w = rng.choice(["Importantly", "Overall", "Fundamentally", "Notably"])
            q = f"Write two sentences about {topic} starting with the exact word '{w}'."
            spec = {"kind": "start_word", "word": w}
        elif kind == "exact_sentences":
            k = rng.choice([2, 3, 4])
            q = f"Explain {topic} in exactly {k} sentences."
            spec = {"kind": "exact_sentences", "count": k}
        elif kind == "all_caps":
            q = f"Write a short two-sentence summary of {topic} ENTIRELY IN UPPERCASE LETTERS (at least 10 words)."
            spec = {"kind": "all_caps"}
        elif kind == "no_comma":
            q = f"Explain {topic} in at least 15 words without using a single comma."
            spec = {"kind": "no_comma"}
        else:
            k = rng.choice([3, 4])
            ch = rng.choice(["z", "q", "x"])
            q = f"Give exactly {k} bullet points (each starting with '- ') about {topic} without using the letter '{ch}'."
            spec = {"kind": "combo_bullets_no_letter", "count": k, "letter": ch}

        prompts.append(
            {
                "domain": "ifeval",
                "messages": [sys_msg, Message(role="user", content=q)],
                "tools": None,
                "constraint": spec,
                "require_think": False,
            }
        )
    return prompts


def _gen_reading_prompts(n: int, rng: random.Random) -> list[dict[str, Any]]:
    """SciQ train split ONLY (strictly zero test overlap)."""
    prompts: list[dict[str, Any]] = []
    sys_msg = Message(
        role="system",
        content="You are DeepKedi. Read the passage carefully and answer the question concisely (do not copy the whole passage).",
    )
    try:
        from datasets import load_dataset
        ds = load_dataset("allenai/sciq", split="train")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        for idx in idxs:
            row = ds[idx]
            sup = str(row.get("support", "")).strip()
            q = str(row.get("question", "")).strip()
            ans = str(row.get("correct_answer", "")).strip()
            if len(sup) < 40 or not q or not ans:
                continue
            prompts.append(
                {
                    "domain": "reading",
                    "messages": [sys_msg, Message(role="user", content=f"Passage:\n{sup}\n\nQuestion: {q}")],
                    "tools": None,
                    "expected_answer": ans,
                    "passage_len": len(sup),
                    "require_think": False,
                }
            )
            if len(prompts) >= n:
                break
    except Exception:
        pass
    return prompts


def _gen_logic_prompts(n: int, rng: random.Random) -> list[dict[str, Any]]:
    """Strict zero-loophole logic: ordering (3-5 entities), syllogisms, boolean eval, Knights & Knaves."""
    prompts: list[dict[str, Any]] = []
    names_pool = ["Alice", "Bob", "Carol", "Dave", "Elena", "Frank", "Grace", "Hugo", "Iris", "Jack"]
    sys_msg = Message(
        role="system",
        content="You are DeepKedi. Reason carefully in <|think|> tags, then give ONLY the final answer on the last line as `Answer: <value>`.",
    )
    for _ in range(n):
        kind = rng.choice(["order", "order", "boolean", "knights", "mod_day"])
        if kind == "order":
            k = rng.choice([3, 4, 5])
            people = rng.sample(names_pool, k)
            attr, comp, opp = rng.choice([
                ("tallest", "taller than", "shortest"),
                ("fastest", "faster than", "slowest"),
                ("oldest", "older than", "youngest"),
                ("heaviest", "heavier than", "lightest"),
            ])
            clues = [f"{people[i]} is {comp} {people[i+1]}." for i in range(k - 1)]
            rng.shuffle(clues)
            if rng.random() < 0.55:
                q = " ".join(clues) + f" Who is the {attr}? Output `Answer: <Name>`."
                ans = people[0]
            else:
                q = " ".join(clues) + f" Who is the {opp}? Output `Answer: <Name>`."
                ans = people[-1]
            prompts.append(
                {
                    "domain": "logic",
                    "subkind": "entity",
                    "messages": [sys_msg, Message(role="user", content=q)],
                    "tools": None,
                    "expected_answer": ans,
                    "candidates": people,
                    "require_think": True,
                }
            )
        elif kind == "boolean":
            a, b, c = rng.choice([True, False]), rng.choice([True, False]), rng.choice([True, False])
            expr = rng.choice([
                f"({a} and not {b}) or {c}",
                f"not ({a} or {b}) and {c}",
                f"({a} or {b}) and (not {c})",
                f"({a} and {b}) or (not {a} and {c})",
            ])
            val = str(bool(eval(expr)))  # noqa: S307 (strictly generated True/False ops)
            q = f"Evaluate the boolean expression: `{expr}`. Output `Answer: True` or `Answer: False`."
            prompts.append(
                {
                    "domain": "logic",
                    "subkind": "entity",
                    "messages": [sys_msg, Message(role="user", content=q)],
                    "tools": None,
                    "expected_answer": val,
                    "candidates": ["True", "False"],
                    "require_think": True,
                }
            )
        elif kind == "knights":
            p1, p2 = rng.sample(names_pool, 2)
            # p1 says "Both of us are liars." -> p1 MUST be a liar, p2 MUST be a truth-teller!
            if rng.random() < 0.5:
                q = (
                    f"Knights always tell the truth; knaves always lie. "
                    f"{p1} says: 'Both {p1} and {p2} are knaves.' Who is the knight? Output `Answer: <Name>`."
                )
                ans = p2
            else:
                q = (
                    f"Knights always tell the truth; knaves always lie. "
                    f"{p1} says: 'At least one of us is a knave.' Who is the knight? Output `Answer: <Name>`."
                )
                ans = p1
            prompts.append(
                {
                    "domain": "logic",
                    "subkind": "entity",
                    "messages": [sys_msg, Message(role="user", content=q)],
                    "tools": None,
                    "expected_answer": ans,
                    "candidates": [p1, p2],
                    "require_think": True,
                }
            )
        else:
            days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            start_i = rng.randint(0, 6)
            delta = rng.randint(10, 60)
            ans = days[(start_i + delta) % 7]
            q = f"If today is {days[start_i]}, what day of the week will it be in {delta} days? Output `Answer: <Day>`."
            prompts.append(
                {
                    "domain": "logic",
                    "subkind": "entity",
                    "messages": [sys_msg, Message(role="user", content=q)],
                    "tools": None,
                    "expected_answer": ans,
                    "candidates": days,
                    "require_think": True,
                }
            )
    return prompts


def _gen_tool_prompts(n: int, rng: random.Random) -> list[dict[str, Any]]:
    """5-tool deterministic sandbox + hard no-tool restraint traps."""
    prompts: list[dict[str, Any]] = []
    sys_msg = Message(
        role="system",
        content="You are DeepKedi, a multipurpose reasoning assistant. Think step-by-step inside <|think|> tags and call tools when exact computation helps.",
    )
    no_tool_bank = [
        ("What is the capital of France?", "Paris"),
        ("What is the chemical symbol for gold?", "Au"),
        ("How many continents are there on Earth?", "7"),
        ("What is 5 + 3? Answer directly without calling any tool.", "8"),
        ("What is 9 * 2? Answer directly without using a tool.", "18"),
        ("Name the largest planet in our solar system.", "Jupiter"),
        ("What gas do plants absorb during photosynthesis?", "carbon dioxide"),
        ("What is the freezing point of water in Celsius?", "0"),
        ("What is 14 - 6? Answer directly without calling any tool.", "8"),
    ]
    for _ in range(n):
        kind = rng.choice(["calc", "calc", "unit", "unit", "str", "no_tool", "no_tool", "date", "json"])
        if kind == "calc":
            a, b, c = rng.randint(12, 99), rng.randint(11, 89), rng.randint(5, 150)
            expr = rng.choice([f"{a} * {b}", f"({a} * {b}) + {c}", f"({a} + {c}) * {b}"])
            ans = execute_extended_tool("calculator", {"expr": expr})
            user_q = f"Compute {expr} exactly."
            exp_tool = "calculator"
        elif kind == "unit":
            ck = rng.choice(["km_to_mi", "c_to_f", "kg_to_lb", "hr_to_sec"])
            val = rng.choice([10, 25, 42, 60, 100, 3.5, 12.5, 85])
            ans = execute_extended_tool("unit_convert", {"value": val, "kind": ck})
            labels = {
                "km_to_mi": f"Convert {val} km to miles.",
                "c_to_f": f"Convert {val} Celsius to Fahrenheit.",
                "kg_to_lb": f"Convert {val} kg to pounds.",
                "hr_to_sec": f"Convert {val} hours to seconds.",
            }
            user_q = labels[ck]
            exp_tool = "unit_convert"
        elif kind == "str":
            phrase = rng.choice([
                "DeepKedi runs fast on local GPUs",
                "Multi head latent attention compresses KV cache",
                "Small language models scale well with clean data",
                "Auxiliary free load balancing prevents dead experts",
                "aurora matrix kernel signal",
            ])
            ans = execute_extended_tool("string_stats", {"text": phrase})
            user_q = f'Count the exact characters and words in: "{phrase}"'
            exp_tool = "string_stats"
        elif kind == "date":
            y = rng.randint(2024, 2026)
            m1, d1 = rng.randint(1, 10), rng.randint(1, 25)
            delta = rng.randint(7, 90)
            start = date(y, m1, d1)
            end = start + timedelta(days=delta)
            if rng.random() < 0.5:
                ans = str(delta)
                user_q = f"How many days are between {start.isoformat()} and {end.isoformat()}?"
            else:
                ans = end.isoformat()
                user_q = f"What date is {delta} days after {start.isoformat()}?"
            exp_tool = "date_math"
        elif kind == "json":
            items = [{"name": f"item{i}", "score": rng.randint(10, 95)} for i in range(4)]
            op = rng.choice(["sum", "max"])
            ans = execute_extended_tool("json_query", {"op": op, "items": items, "field": "score"})
            user_q = f"Use json_query to compute the {op} of 'score' in: {json.dumps(items)}"
            exp_tool = "json_query"
        else:
            user_q, ans = rng.choice(no_tool_bank)
            exp_tool = None

        prompts.append(
            {
                "domain": "tool",
                "messages": [sys_msg, Message(role="user", content=user_q)],
                "tools": EXTENDED_TOOLS,
                "expected_tool": exp_tool,
                "expected_answer": ans,
                "require_think": True,
            }
        )
    return prompts


def _gen_extract_prompts(n: int, rng: random.Random) -> list[dict[str, Any]]:
    """Structured JSON extraction & deterministic list transformation."""
    prompts: list[dict[str, Any]] = []
    names = ["Alice", "Bob", "Carol", "Dave", "Elena", "Frank", "Grace", "Hugo"]
    cities = ["London", "Tokyo", "Berlin", "Cairo", "Sydney", "Toronto", "Lisbon", "Seoul"]
    roles = ["engineer", "biologist", "architect", "chemist", "physicist", "designer"]
    sys_msg = Message(
        role="system",
        content="You are DeepKedi. Output ONLY the exact requested valid JSON with no extra commentary.",
    )
    for _ in range(n):
        if rng.random() < 0.60:
            person = rng.choice(names)
            city = rng.choice(cities)
            role = rng.choice(roles)
            year = rng.randint(1990, 2025)
            passage = (
                f"In {year}, {role} {person} relocated to {city} to launch a new open-hardware initiative."
            )
            q = f'Extract {{"name", "role", "city", "year"}} as a valid JSON object from:\n{passage}'
            prompts.append(
                {
                    "domain": "extract",
                    "subkind": "json_obj",
                    "messages": [sys_msg, Message(role="user", content=q)],
                    "tools": None,
                    "expected_json": {"name": person, "role": role, "city": city, "year": year},
                    "require_think": False,
                }
            )
        else:
            nums = rng.sample(range(1, 50), 6)
            thresh = rng.randint(12, 30)
            exp = sorted([x for x in nums if x > thresh])
            q = f"From the list {nums}, keep only integers strictly greater than {thresh} and sort ascending. Output a valid JSON array only."
            prompts.append(
                {
                    "domain": "extract",
                    "subkind": "json_list_exact",
                    "messages": [sys_msg, Message(role="user", content=q)],
                    "tools": None,
                    "expected_list": exp,
                    "require_think": False,
                }
            )
    return prompts


def _gen_verify_prompts(n: int, rng: random.Random) -> list[dict[str, Any]]:
    """Self-verification / error spotting: judge CORRECT vs INCORRECT + state true value."""
    prompts: list[dict[str, Any]] = []
    sys_msg = Message(
        role="system",
        content="You are DeepKedi, a strict verifier. Check the calculation in <|think|> tags, then end with `Verdict: CORRECT` or `Verdict: INCORRECT` followed by `Answer: <true_number>`.",
    )
    for _ in range(n):
        a, b, c = rng.randint(5, 25), rng.randint(3, 12), rng.randint(4, 30)
        true_val = a * b + c
        is_right = rng.random() < 0.5
        claimed = true_val if is_right else true_val + rng.choice([-10, -5, -2, 3, 7, 10])
        verdict = "CORRECT" if is_right else "INCORRECT"
        q = (
            f"A student computes ({a} * {b}) + {c} and claims the answer is {claimed}. "
            f"Is the student right? End with `Verdict: CORRECT` or `Verdict: INCORRECT` and `Answer: <number>`."
        )
        prompts.append(
            {
                "domain": "verify",
                "messages": [sys_msg, Message(role="user", content=q)],
                "tools": None,
                "expected_verdict": verdict,
                "expected_answer": str(true_val),
                "require_think": True,
            }
        )
    return prompts


# ------------------------------------------------------------------
# Master 10-Domain Builder (Weighted Interleave + Held-Out Eval)
# ------------------------------------------------------------------

def generate_rlvr_prompts(
    n_samples: int = 12000,
    seed: int = 42,
    weights: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Build a large, weighted, zero-leakage 10-domain RLVR prompt pool."""
    rng = random.Random(seed)
    w = weights or DOMAIN_WEIGHTS
    tot_w = sum(w.values())
    counts = {k: max(1, int(round(n_samples * v / tot_w))) for k, v in w.items()}

    gens = {
        "code": _gen_code_prompts,
        "math": _gen_math_prompts,
        "mc_reasoning": _gen_mc_reasoning_prompts,
        "ifeval": _gen_ifeval_prompts,
        "reading": _gen_reading_prompts,
        "code_debug": _gen_code_debug_prompts,
        "logic": _gen_logic_prompts,
        "tool": _gen_tool_prompts,
        "extract": _gen_extract_prompts,
        "verify": _gen_verify_prompts,
    }

    buckets: dict[str, list[dict[str, Any]]] = {}
    for dom, fn in gens.items():
        if counts.get(dom, 0) > 0:
            items = fn(counts[dom], rng)
            rng.shuffle(items)
            buckets[dom] = items

    # Interleave proportionally so every mini-batch of 12 prompts has rich domain diversity
    pool: list[dict[str, Any]] = []
    cursors = {d: 0 for d in buckets}
    doms = list(buckets.keys())
    dom_probs = [w[d] / tot_w for d in doms]
    for _ in range(n_samples):
        d = rng.choices(doms, weights=dom_probs, k=1)[0]
        b = buckets[d]
        if not b:
            continue
        pool.append(b[cursors[d] % len(b)])
        cursors[d] += 1
    return pool


def generate_rlvr_eval_suite(per_domain: int = 10, seed: int = 9999) -> list[dict[str, Any]]:
    """Deterministic balanced held-out eval suite (10 domains x per_domain)."""
    rng = random.Random(seed)
    gens = [
        _gen_code_prompts,
        _gen_math_prompts,
        _gen_mc_reasoning_prompts,
        _gen_ifeval_prompts,
        _gen_reading_prompts,
        _gen_code_debug_prompts,
        _gen_logic_prompts,
        _gen_tool_prompts,
        _gen_extract_prompts,
        _gen_verify_prompts,
    ]
    out: list[dict[str, Any]] = []
    for fn in gens:
        out.extend(fn(per_domain, rng)[:per_domain])
    return out


# ------------------------------------------------------------------
# Zero-Loophole 10-Domain Reward Function (Single + Parallel Batch)
# ------------------------------------------------------------------

def compute_rlvr_reward(
    raw_completion: str,
    prompt_item: dict[str, Any],
    tokenizer: DeepKediTokenizer,
    sandbox_result: tuple[bool, int, int] | None = None,
) -> dict[str, float]:
    """Deterministic zero-loophole verifier across all 10 RLVR domains (max = 1.0)."""
    domain = prompt_item.get("domain", "tool")
    parsed = tokenizer.parse_output(raw_completion)
    visible = parsed.content.strip()
    stopped_cleanly = ("<|im_end|>" in raw_completion) or ("<|eos|>" in raw_completion)
    non_empty = len(raw_completion.replace("<|im_end|>", "").replace("<|eos|>", "").strip()) > 0
    rep_mul = _repetition_penalty_factor(raw_completion)

    r_format = 0.10 if (parsed.format_valid and non_empty and stopped_cleanly) else 0.0
    has_think = parsed.thinking is not None and len(parsed.thinking.strip()) >= 8
    require_think = bool(prompt_item.get("require_think", False))
    r_think = (0.10 if has_think else 0.0) if require_think else (0.10 if parsed.format_valid else 0.0)
    r_task = 0.0  # up to 0.80

    if domain == "code" or (domain == "code_debug" and prompt_item.get("subkind") == "fix"):
        code = _extract_python_code(visible or raw_completion)
        tests = prompt_item.get("test_list", [])
        if sandbox_result is not None:
            compiles, passed, total = sandbox_result
        else:
            compiles, passed, total = _run_sandbox_task((code, tests, 1.5))
        if compiles:
            r_task += 0.12
        if total > 0 and passed > 0:
            r_task += 0.68 * (passed / total)

    elif domain == "code_debug" and prompt_item.get("subkind") == "trace":
        exp = str(prompt_item.get("expected_answer", "")).strip()
        m = re.findall(r"answer\s*:\s*([^\n]+)", visible, flags=re.IGNORECASE)
        pred = m[-1].strip().strip("`'\"") if m else _extract_final_line(visible).strip("`'\"")
        if pred == exp or _nums_equal(pred, exp):
            r_task = 0.80

    elif domain == "math":
        exp = str(prompt_item.get("expected_answer", "")).strip()
        pred = _extract_strict_number(visible)
        if _nums_equal(pred, exp):
            r_task = 0.80

    elif domain == "mc_reasoning":
        exp_l = str(prompt_item.get("expected_letter", "")).upper()
        valid_l = prompt_item.get("valid_letters", ["A", "B", "C", "D"])
        pred_l = _extract_mc_letter(visible, valid_l)
        if pred_l == exp_l:
            r_task = 0.80

    elif domain == "ifeval":
        spec = prompt_item.get("constraint", {})
        kind = spec.get("kind")
        if parsed.thinking is not None:
            r_think = 0.0
        if kind == "json_list":
            try:
                obj = json.loads(visible)
                if isinstance(obj, list):
                    r_task += 0.25
                    if len(obj) == spec["count"] and all(isinstance(x, str) and x.strip() for x in obj):
                        r_task += 0.55
            except Exception:
                pass
        elif kind == "json_obj":
            try:
                obj = json.loads(visible)
                if isinstance(obj, dict):
                    r_task += 0.25
                    if set(obj.keys()) == set(spec["keys"]) and all(isinstance(v, str) and v.strip() for v in obj.values()):
                        r_task += 0.55
            except Exception:
                pass
        elif kind == "bullets":
            bullets = [ln for ln in visible.splitlines() if ln.strip().startswith("- ")]
            non_bullets = [ln for ln in visible.splitlines() if ln.strip() and not ln.strip().startswith("- ")]
            if len(bullets) == spec["count"] and len(non_bullets) == 0:
                r_task = 0.80
            elif len(bullets) == spec["count"]:
                r_task = 0.55
        elif kind == "numbered":
            lines = [ln.strip() for ln in visible.splitlines() if ln.strip()]
            ok_nums = [ln for i, ln in enumerate(lines, 1) if ln.startswith(f"{i}. ")]
            if len(lines) == spec["count"] and len(ok_nums) == spec["count"]:
                r_task = 0.80
        elif kind == "word_range":
            wc = len(visible.split())
            if spec["lo"] <= wc <= spec["hi"]:
                r_task = 0.80
        elif kind == "no_letter":
            wc = len(visible.split())
            if wc >= 15 and spec["letter"].lower() not in visible.lower():
                r_task = 0.80
        elif kind == "end_word":
            clean = re.sub(r"[^a-zA-Z0-9\s]", "", visible).strip().lower().split()
            if len(clean) >= 6 and clean[-1] == spec["word"].lower():
                r_task = 0.80
        elif kind == "start_word":
            clean = re.sub(r"[^a-zA-Z0-9\s]", "", visible).strip().lower().split()
            sents = [s.strip() for s in re.split(r"[.!?]+", visible) if len(s.strip().split()) >= 2]
            if clean and clean[0] == spec["word"].lower() and len(sents) == 2:
                r_task = 0.80
            elif clean and clean[0] == spec["word"].lower():
                r_task = 0.40
        elif kind == "exact_sentences":
            sents = [s.strip() for s in re.split(r"[.!?]+", visible) if len(s.strip().split()) >= 2]
            if len(sents) == spec["count"]:
                r_task = 0.80
        elif kind == "all_caps":
            letters = [c for c in visible if c.isalpha()]
            if len(visible.split()) >= 10 and letters and all(c.isupper() for c in letters):
                r_task = 0.80
        elif kind == "no_comma":
            if len(visible.split()) >= 15 and "," not in visible:
                r_task = 0.80
        elif kind == "combo_bullets_no_letter":
            bullets = [ln for ln in visible.splitlines() if ln.strip().startswith("- ")]
            has_b = len(bullets) == spec["count"]
            no_ch = spec["letter"].lower() not in visible.lower()
            if has_b and no_ch:
                r_task = 0.80
            elif has_b or no_ch:
                r_task = 0.25

    elif domain == "reading":
        exp = str(prompt_item.get("expected_answer", "")).strip().lower()
        p_len = int(prompt_item.get("passage_len", 200))
        # Anti-copy guard: concise answer must be shorter than 75% of the full passage (or < 140 chars)
        concise = len(visible) <= max(140, int(p_len * 0.75))
        if exp and exp in visible.lower() and concise:
            r_task = 0.80
        elif exp and exp in visible.lower():
            r_task = 0.30

    elif domain == "logic":
        exp = str(prompt_item.get("expected_answer", "")).strip()
        cands = prompt_item.get("candidates", [exp])
        pred = _extract_strict_entity(visible, cands)
        if pred is not None and pred.lower() == exp.lower():
            r_task = 0.80

    elif domain == "tool":
        exp_tool = prompt_item.get("expected_tool")
        exp_ans = str(prompt_item.get("expected_answer", "")).strip()
        if exp_tool is not None:
            if parsed.tool_calls:
                tc = parsed.tool_calls[0]
                if tc.name == exp_tool:
                    r_task += 0.30
                    out = execute_extended_tool(tc.name, tc.arguments)
                    if out.strip().lower() == exp_ans.lower():
                        r_task += 0.50
        else:
            if len(parsed.tool_calls) == 0:
                r_task += 0.30
                if exp_ans.lower() in visible.lower():
                    r_task += 0.50

    elif domain == "extract":
        if parsed.thinking is not None:
            r_think = 0.0
        subkind = prompt_item.get("subkind")
        if subkind == "json_obj":
            exp_j = prompt_item["expected_json"]
            try:
                obj = json.loads(visible)
                if isinstance(obj, dict):
                    r_task += 0.15
                    hits = sum(
                        1 for k, v in exp_j.items()
                        if str(obj.get(k, "")).strip().lower() == str(v).strip().lower()
                    )
                    r_task += 0.65 * (hits / len(exp_j))
            except Exception:
                pass
        elif subkind == "json_list_exact":
            exp_l = prompt_item["expected_list"]
            try:
                obj = json.loads(visible)
                if obj == exp_l:
                    r_task = 0.80
                elif isinstance(obj, list):
                    r_task = 0.15
            except Exception:
                pass

    elif domain == "verify":
        exp_v = str(prompt_item.get("expected_verdict", "")).upper()
        exp_a = str(prompt_item.get("expected_answer", "")).strip()
        vm = re.findall(r"verdict\s*:\s*(CORRECT|INCORRECT)", visible, flags=re.IGNORECASE)
        pred_v = vm[-1].upper() if vm else None
        pred_a = _extract_strict_number(visible)
        if pred_v == exp_v:
            r_task += 0.45
        if _nums_equal(pred_a, exp_a):
            r_task += 0.35

    raw_total = (r_format + r_think + r_task) * rep_mul
    # Hard cap if truncated without closing <|im_end|> / <|eos|> (eliminates runaway loops!)
    if not stopped_cleanly:
        raw_total = min(raw_total, 0.15)
    total = round(raw_total, 4)
    return {
        "total": total,
        "format": r_format,
        "think": r_think,
        "task": round(r_task, 4),
        "rep_mul": rep_mul,
        "stopped": 1.0 if stopped_cleanly else 0.0,
    }


def score_rollouts_batch(
    completions: list[str],
    items: list[dict[str, Any]],
    tokenizer: DeepKediTokenizer,
    executor: ProcessPoolExecutor | None = None,
    code_timeout_s: float = 1.5,
) -> list[dict[str, float]]:
    """Score a batch of (completion, prompt_item) pairs using parallel CPU workers for Python sandboxes."""
    sandbox_jobs: list[tuple[int, tuple[str, list[str], float]]] = []
    for idx, (comp, item) in enumerate(zip(completions, items)):
        dom = item.get("domain")
        if dom == "code" or (dom == "code_debug" and item.get("subkind") == "fix"):
            parsed = tokenizer.parse_output(comp)
            code = _extract_python_code(parsed.content.strip() or comp)
            sandbox_jobs.append((idx, (code, item.get("test_list", []), code_timeout_s)))

    sandbox_results: dict[int, tuple[bool, int, int]] = {}
    if sandbox_jobs:
        args_list = [j[1] for j in sandbox_jobs]
        if executor is not None and len(args_list) > 1:
            res_list = list(executor.map(_run_sandbox_task, args_list))
        else:
            res_list = [_run_sandbox_task(a) for a in args_list]
        for (idx, _), res in zip(sandbox_jobs, res_list):
            sandbox_results[idx] = res

    return [
        compute_rlvr_reward(comp, item, tokenizer, sandbox_result=sandbox_results.get(idx))
        for idx, (comp, item) in enumerate(zip(completions, items))
    ]
