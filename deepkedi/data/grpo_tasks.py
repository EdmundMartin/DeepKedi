"""6-Domain Deterministic Verifiable GRPO Task & Reward Suite for DeepKedi-376M+.

Zero LLM-as-judge, zero overlap with eval benchmarks (ARC, HellaSwag, PIQA,
ArithMark, MMLU, HumanEval remain 100% untouched):

  1. ``tool`` (20%):    Multi-tool calling (calculator, unit_convert, string_stats,
                        date_math, json_query) + no-tool restraint traps.
  2. ``math`` (20%):    GSM8K train split + procedural algebra/percentage word problems.
  3. ``code`` (20%):    MBPP train split (374 tasks, zero test/HumanEval overlap) with
                        dense partial sandbox reward (compile + partial + full pass).
  4. ``ifeval`` (15%):  Verifiable instruction/format constraints (exact sentence count,
                        JSON array, bullet count, word cap, forbidden letter, end word).
  5. ``logic`` (15%):   Procedural 3-4 entity ordering deduction puzzles + structured JSON
                        extraction from short passages.
  6. ``reading`` (10%): SciQ train split (strictly train, never test) passage QA.
"""

from __future__ import annotations

from datetime import date, timedelta
import json
import random
import re
import subprocess
import sys
from typing import Any

from deepkedi.data.synthetic_tasks import TOOL_DEFINITIONS, execute_tool as _base_execute_tool
from deepkedi.tokenizer import DeepKediTokenizer, Message, ToolDefinition


# ------------------------------------------------------------------
# Extended Deterministic Tool Sandbox (5 Tools)
# ------------------------------------------------------------------

EXTENDED_TOOLS: list[ToolDefinition] = list(TOOL_DEFINITIONS) + [
    ToolDefinition(
        name="date_math",
        description="Compute days_between(d1, d2) or add_days(d1, n) in YYYY-MM-DD",
        parameters={"op": "str", "d1": "str", "d2": "str?", "n": "int?"},
    ),
    ToolDefinition(
        name="json_query",
        description="Extract field or sum/max from a JSON list of objects",
        parameters={"op": "str", "items": "list", "field": "str"},
    ),
]


def execute_extended_tool(name: str, arguments: dict[str, Any]) -> str:
    if name in {"calculator", "unit_convert", "string_stats"}:
        return _base_execute_tool(name, arguments)
    try:
        if name == "date_math":
            op = str(arguments.get("op", ""))
            d1 = date.fromisoformat(str(arguments["d1"]))
            if op == "days_between":
                d2 = date.fromisoformat(str(arguments["d2"]))
                return str(abs((d2 - d1).days))
            if op == "add_days":
                n = int(arguments["n"])
                return (d1 + timedelta(days=n)).isoformat()
            return f"error: unknown op {op}"
        if name == "json_query":
            op = str(arguments.get("op", ""))
            items = arguments.get("items", [])
            field = str(arguments.get("field", ""))
            vals = [x[field] for x in items if isinstance(x, dict) and field in x]
            if op == "sum":
                s = sum(float(v) for v in vals)
                return str(int(s) if s.is_integer() else round(s, 4))
            if op == "max":
                m = max(float(v) for v in vals)
                return str(int(m) if m.is_integer() else round(m, 4))
            if op == "count":
                return str(len(vals))
            return f"error: unknown op {op}"
        return f"error: unknown tool {name}"
    except Exception as exc:
        return f"error: {exc}"


# ------------------------------------------------------------------
# Helpers: Repetition Guard, Code Sandbox, Number Extraction
# ------------------------------------------------------------------

def _repetition_penalty_factor(text: str) -> float:
    """Gentle multiplier in [0.5, 1.0] penalizing degenerate n-gram looping."""
    words = text.split()
    if len(words) < 24:
        return 1.0
    grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
    unique_ratio = len(set(grams)) / max(len(grams), 1)
    if unique_ratio < 0.45:
        return 0.5
    if unique_ratio < 0.65:
        return 0.8
    return 1.0


def _extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # Fallback: start from first def/import line
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if ln.lstrip().startswith(("def ", "import ", "from ")):
            return "\n".join(lines[i:]).strip()
    return text.strip()


def _verify_python_sandbox(code: str, test_list: list[str], timeout_s: float = 1.5) -> tuple[bool, int, int]:
    """Run candidate Python code against assertions in a subprocess. Returns (compiles, passed, total)."""
    if not code.strip():
        return False, 0, len(test_list)
    try:
        compile(code, "<candidate>", "exec")
    except SyntaxError:
        return False, 0, len(test_list)

    runner = (
        "import json\n"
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


def _extract_last_number(text: str) -> str | None:
    cleaned = text.replace(",", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
    return nums[-1] if nums else None


def _nums_equal(pred: str | None, expected: str) -> bool:
    if pred is None:
        return False
    try:
        return abs(float(pred) - float(expected.replace(",", ""))) < 1e-4
    except ValueError:
        return pred.strip().lower() == expected.strip().lower()


# ------------------------------------------------------------------
# Domain Generators
# ------------------------------------------------------------------

def _gen_tool_prompts(n: int, rng: random.Random) -> list[dict[str, Any]]:
    prompts: list[dict[str, Any]] = []
    sys_msg = Message(
        role="system",
        content="You are DeepKedi. Think briefly in <|think|> tags and call a tool only when needed.",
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
            val = rng.choice([10, 25, 42, 60, 100, 3.5, 12.5])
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
            ])
            ans = execute_extended_tool("string_stats", {"text": phrase})
            user_q = f"Count the exact characters and words in: \"{phrase}\""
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


def _gen_math_prompts(n: int, rng: random.Random) -> list[dict[str, Any]]:
    prompts: list[dict[str, Any]] = []
    sys_msg = Message(
        role="system",
        content="You are DeepKedi, a careful math assistant. Show concise reasoning in <|think|> tags and state the final numeric answer clearly.",
    )
    # Mix 70% real GSM8K train + 30% procedural algebra/percentages
    n_gsm = int(round(n * 0.70))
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
        kind = rng.choice(["linear", "pct", "rate"])
        if kind == "linear":
            x = rng.randint(2, 25)
            a = rng.randint(2, 9)
            b = rng.randint(3, 40)
            c = a * x + b
            q = f"Solve for x: {a}x + {b} = {c}. Give only the integer value of x at the end."
            ans = str(x)
        elif kind == "pct":
            base = rng.choice([80, 120, 150, 200, 250, 400, 500])
            pct = rng.choice([10, 15, 20, 25, 30, 40])
            ans = str(int(base * pct / 100))
            q = f"What is {pct}% of {base}?"
        else:
            speed = rng.randint(30, 80)
            hrs = rng.randint(2, 6)
            ans = str(speed * hrs)
            q = f"A train travels at {speed} km/h for {hrs} hours. How many kilometers does it travel?"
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


def _gen_code_prompts(n: int, rng: random.Random) -> list[dict[str, Any]]:
    prompts: list[dict[str, Any]] = []
    sys_msg = Message(
        role="system",
        content="You are DeepKedi, an expert Python programmer. Think briefly if needed, then provide clean, working Python code in a ```python block.",
    )
    try:
        from datasets import load_dataset
        ds = load_dataset("google-research-datasets/mbpp", "full", split="train")
        rows = list(ds)
        rng.shuffle(rows)
        for row in rows:
            tests = list(row.get("test_list") or [])
            text = str(row.get("text", "")).strip()
            if not text or not tests:
                continue
            # Include exact function signature hint from first assert so name matches cleanly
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
            if len(prompts) >= n:
                break
    except Exception:
        pass
    return prompts


def _gen_ifeval_prompts(n: int, rng: random.Random) -> list[dict[str, Any]]:
    prompts: list[dict[str, Any]] = []
    sys_msg = Message(
        role="system",
        content="You are DeepKedi. Follow every formatting constraint strictly and output only the requested answer.",
    )
    topics = [
        "photosynthesis", "gravity", "neural networks", "the ocean", "solar energy",
        "sleep", "exercise", "coffee", "volcanoes", "python programming",
    ]
    categories = [
        ("fruits", 4), ("planets", 4), ("programming languages", 4),
        ("oceans", 3), ("primary colors", 3), ("musical instruments", 5),
    ]
    for _ in range(n):
        kind = rng.choice(["json_list", "bullets", "max_words", "no_letter", "end_word", "exact_sentences"])
        topic = rng.choice(topics)
        if kind == "json_list":
            cat, k = rng.choice(categories)
            q = f"Output a valid JSON array of exactly {k} {cat} (strings only, no extra text)."
            spec = {"kind": "json_list", "count": k}
        elif kind == "bullets":
            k = rng.choice([3, 4])
            q = f"Give exactly {k} bullet points (each starting with '- ') explaining {topic}."
            spec = {"kind": "bullets", "count": k}
        elif kind == "max_words":
            lim = rng.choice([25, 35, 45])
            q = f"Explain {topic} clearly in at most {lim} words."
            spec = {"kind": "max_words", "max_words": lim}
        elif kind == "no_letter":
            ch = rng.choice(["z", "q", "x", "j"])
            q = f"Write a short explanation of {topic} (at least 12 words) without using the letter '{ch}'."
            spec = {"kind": "no_letter", "letter": ch}
        elif kind == "end_word":
            w = rng.choice(["energy", "science", "today", "world", "nature"])
            q = f"Write one or two sentences about {topic} that ends with the exact word '{w}'."
            spec = {"kind": "end_word", "word": w}
        else:
            k = rng.choice([2, 3])
            q = f"Explain {topic} in exactly {k} sentences."
            spec = {"kind": "exact_sentences", "count": k}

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


def _gen_logic_prompts(n: int, rng: random.Random) -> list[dict[str, Any]]:
    prompts: list[dict[str, Any]] = []
    names_pool = ["Alice", "Bob", "Carol", "Dave", "Elena", "Frank", "Grace", "Hugo"]
    cities = ["London", "Tokyo", "Berlin", "Cairo", "Sydney", "Toronto", "Lisbon", "Seoul"]
    sys_logic = Message(
        role="system",
        content="You are DeepKedi. Reason carefully in <|think|> tags before giving your concise final answer.",
    )
    sys_json = Message(
        role="system",
        content="You are DeepKedi. Extract the requested fields accurately as a valid JSON object.",
    )
    for _ in range(n):
        if rng.random() < 0.55:
            # 3-4 entity ordering puzzle
            k = rng.choice([3, 4])
            people = rng.sample(names_pool, k)
            # True order: people[0] > people[1] > ... > people[-1]
            attr, comp = rng.choice([
                ("tallest", "taller than"),
                ("fastest", "faster than"),
                ("oldest", "older than"),
            ])
            clues = [f"{people[i]} is {comp} {people[i+1]}." for i in range(k - 1)]
            rng.shuffle(clues)
            ask_top = rng.random() < 0.6
            if ask_top:
                q = " ".join(clues) + f" Who is the {attr}?"
                ans = people[0]
            else:
                opp = {"tallest": "shortest", "fastest": "slowest", "oldest": "youngest"}[attr]
                q = " ".join(clues) + f" Who is the {opp}?"
                ans = people[-1]
            prompts.append(
                {
                    "domain": "logic",
                    "subkind": "order",
                    "messages": [sys_logic, Message(role="user", content=q)],
                    "tools": None,
                    "expected_answer": ans,
                    "require_think": True,
                }
            )
        else:
            # Structured JSON extraction
            person = rng.choice(names_pool)
            city = rng.choice(cities)
            year = rng.randint(1985, 2024)
            passage = (
                f"In {year}, researcher {person} moved to {city} to lead an open-source robotics lab. "
                f"Their work focused on lightweight embedded intelligence."
            )
            q = f'Extract {{"name", "city", "year"}} as a valid JSON object from this passage:\n{passage}'
            prompts.append(
                {
                    "domain": "logic",
                    "subkind": "json_extract",
                    "messages": [sys_json, Message(role="user", content=q)],
                    "tools": None,
                    "expected_json": {"name": person, "city": city, "year": year},
                    "require_think": False,
                }
            )
    return prompts


def _gen_reading_prompts(n: int, rng: random.Random) -> list[dict[str, Any]]:
    """SciQ train split ONLY (strictly zero test split overlap)."""
    prompts: list[dict[str, Any]] = []
    sys_msg = Message(
        role="system",
        content="You are DeepKedi. Read the passage carefully and answer the question concisely.",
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
            user_q = f"Passage:\n{sup}\n\nQuestion: {q}"
            prompts.append(
                {
                    "domain": "reading",
                    "messages": [sys_msg, Message(role="user", content=user_q)],
                    "tools": None,
                    "expected_answer": ans,
                    "require_think": False,
                }
            )
            if len(prompts) >= n:
                break
    except Exception:
        pass
    return prompts


def generate_multidomain_grpo_prompts(
    n_samples: int = 720,
    seed: int = 123,
) -> list[dict[str, Any]]:
    """Build a strictly domain-balanced 6-domain GRPO suite interleaved round-robin.

    With ``prompts_per_step = 6``, every single GRPO optimizer step sees exactly one
    prompt from each of the 6 domains: tool, math, code, ifeval, logic, reading.
    """
    rng = random.Random(seed)
    per_dom = max(1, (n_samples + 5) // 6)
    buckets = [
        _gen_tool_prompts(per_dom, rng),
        _gen_math_prompts(per_dom, rng),
        _gen_code_prompts(per_dom, rng),
        _gen_ifeval_prompts(per_dom, rng),
        _gen_logic_prompts(per_dom, rng),
        _gen_reading_prompts(per_dom, rng),
    ]
    for b in buckets:
        rng.shuffle(b)

    # Round-robin interleave so every consecutive 6-prompt slice covers all 6 domains
    items: list[dict[str, Any]] = []
    max_len = max(len(b) for b in buckets)
    for i in range(max_len):
        for b in buckets:
            if i < len(b):
                items.append(b[i])
    return items[:n_samples]


# ------------------------------------------------------------------
# Unified 6-Domain Deterministic Reward Verifier
# ------------------------------------------------------------------

def compute_multidomain_reward(
    raw_completion: str, prompt_item: dict[str, Any], tokenizer: DeepKediTokenizer
) -> dict[str, float]:
    domain = prompt_item.get("domain", "tool")
    parsed = tokenizer.parse_output(raw_completion)
    visible = parsed.content.strip()
    non_empty = len(raw_completion.replace("<|im_end|>", "").replace("<|eos|>", "").strip()) > 0
    rep_mul = _repetition_penalty_factor(raw_completion)

    r_format = 0.15 if (parsed.format_valid and non_empty) else 0.0
    has_think = parsed.thinking is not None and len(parsed.thinking.strip()) >= 6
    require_think = bool(prompt_item.get("require_think", False))
    r_think = (0.15 if has_think else 0.0) if require_think else (0.15 if parsed.format_valid else 0.0)
    r_task = 0.0  # up to 0.70

    if domain == "tool":
        exp_tool = prompt_item.get("expected_tool")
        exp_ans = str(prompt_item.get("expected_answer", "")).strip()
        if exp_tool is not None:
            if parsed.tool_calls:
                tc = parsed.tool_calls[0]
                if tc.name == exp_tool:
                    r_task += 0.30
                    out = execute_extended_tool(tc.name, tc.arguments)
                    if out.strip().lower() == exp_ans.lower():
                        r_task += 0.40
        else:
            if len(parsed.tool_calls) == 0:
                r_task += 0.30
            if exp_ans.lower() in visible.lower():
                r_task += 0.40

    elif domain == "math":
        exp_ans = str(prompt_item.get("expected_answer", "")).strip()
        pred_num = _extract_last_number(visible)
        if _nums_equal(pred_num, exp_ans):
            r_task = 0.70
        elif exp_ans in visible:
            r_task = 0.35

    elif domain == "code":
        code = _extract_python_code(visible or raw_completion)
        tests = prompt_item.get("test_list", [])
        compiles, passed, total = _verify_python_sandbox(code, tests)
        if compiles:
            r_task += 0.15
        if total > 0 and passed > 0:
            r_task += 0.55 * (passed / total)

    elif domain == "ifeval":
        spec = prompt_item.get("constraint", {})
        kind = spec.get("kind")
        # Penalize stray <|think|> on strict format tasks
        if parsed.thinking is not None:
            r_think = 0.0
        if kind == "json_list":
            try:
                obj = json.loads(visible)
                if isinstance(obj, list):
                    r_task += 0.30
                    if len(obj) == spec["count"] and all(isinstance(x, str) and x.strip() for x in obj):
                        r_task += 0.40
            except Exception:
                pass
        elif kind == "bullets":
            bullets = [ln for ln in visible.splitlines() if ln.strip().startswith("- ")]
            if len(bullets) == spec["count"]:
                r_task = 0.70
            elif len(bullets) > 0:
                r_task = 0.25
        elif kind == "max_words":
            wc = len(visible.split())
            if 5 <= wc <= spec["max_words"]:
                r_task = 0.70
            elif wc <= spec["max_words"] + 10:
                r_task = 0.25
        elif kind == "no_letter":
            wc = len(visible.split())
            if wc >= 12 and spec["letter"].lower() not in visible.lower():
                r_task = 0.70
            elif wc >= 8 and spec["letter"].lower() not in visible.lower():
                r_task = 0.35
        elif kind == "end_word":
            clean = re.sub(r"[^a-zA-Z0-9\s]", "", visible).strip().lower().split()
            if clean and clean[-1] == spec["word"].lower():
                r_task = 0.70
        elif kind == "exact_sentences":
            sents = [s.strip() for s in re.split(r"[.!?]+", visible) if len(s.strip().split()) >= 2]
            if len(sents) == spec["count"]:
                r_task = 0.70

    elif domain == "logic":
        if prompt_item.get("subkind") == "json_extract":
            exp_j = prompt_item["expected_json"]
            if parsed.thinking is not None:
                r_think = 0.0
            try:
                m = re.search(r"\{.*\}", visible, flags=re.DOTALL)
                obj = json.loads(m.group(0) if m else visible)
                if isinstance(obj, dict):
                    r_task += 0.15
                    hits = sum(
                        1
                        for k, v in exp_j.items()
                        if str(obj.get(k, "")).strip().lower() == str(v).strip().lower()
                    )
                    r_task += 0.55 * (hits / len(exp_j))
            except Exception:
                pass
        else:
            exp_ans = str(prompt_item.get("expected_answer", "")).strip()
            if exp_ans.lower() in visible.lower():
                r_task = 0.70

    elif domain == "reading":
        exp_ans = str(prompt_item.get("expected_answer", "")).strip()
        if exp_ans.lower() in visible.lower():
            r_task = 0.70

    total = round((r_format + r_think + r_task) * rep_mul, 4)
    return {
        "total": total,
        "format": r_format,
        "think": r_think,
        "task": round(r_task, 4),
        "rep_mul": rep_mul,
    }
