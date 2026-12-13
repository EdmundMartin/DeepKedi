"""Multi-benchmark synthetic tasks for reasoning, recall, tool-calling, and GRPO RL.

Includes:
  1. ``generate_multihop_dataset``: Multi-hop variable state tracking (mod-10 arithmetic chains)
     designed to test latent depth & Looped vs. Non-Looped test-time loop extrapolation!
  2. ``generate_recall_dataset``: Associative key-value Needle-in-a-Haystack retrieval to
     compare GQA vs. MLA vs. Hybrid GLA attention fidelity.
  3. ``generate_tool_sft_dataset``: Realistic multi-turn System + Tools + Thinking + Tool Call
     + Tool Response + Final Answer conversations with deterministic tool execution.
  4. ``generate_grpo_math_tool_prompts``: Prompts + ground-truth verifiers for GRPO RL.
"""

from __future__ import annotations

import ast
import math
import operator
import random
from typing import Any

from deepkedi.tokenizer import Message, ToolCall, ToolDefinition


# ------------------------------------------------------------------
# Deterministic Tools for SFT & RL Environments
# ------------------------------------------------------------------

TOOL_DEFINITIONS: list[ToolDefinition] = [
    ToolDefinition(
        name="calculator",
        description="Eval arithmetic expr",
        parameters={"expr": "str"},
    ),
    ToolDefinition(
        name="unit_convert",
        description="Convert km_to_mi|c_to_f|kg_to_lb|hr_to_sec",
        parameters={"value": "num", "kind": "str"},
    ),
    ToolDefinition(
        name="string_stats",
        description="Count chars and words",
        parameters={"text": "str"},
    ),
]

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval_expr(expr: str) -> int | float:
    node = ast.parse(expr.strip(), mode="eval").body

    def _eval(n: ast.AST) -> int | float:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_OPS:
            return _SAFE_OPS[type(n.op)](_eval(n.operand))
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_OPS:
            left, right = _eval(n.left), _eval(n.right)
            if isinstance(n.op, ast.Pow) and abs(right) > 12:
                raise ValueError("exponent too large")
            return _SAFE_OPS[type(n.op)](left, right)
        raise ValueError(f"Unsupported expression node: {type(n).__name__}")

    return _eval(node)


def execute_tool(name: str, arguments: dict[str, Any]) -> str:
    """Safely execute a built-in DeepKedi tool and return a deterministic string output."""
    try:
        if name == "calculator":
            res = _safe_eval_expr(str(arguments["expr"]))
            if isinstance(res, float) and res.is_integer():
                res = int(res)
            return str(res)
        if name == "unit_convert":
            val = float(arguments["value"])
            kind = str(arguments["kind"])
            if kind == "km_to_mi":
                return f"{val * 0.621371:.2f}"
            if kind == "c_to_f":
                return f"{val * 9.0 / 5.0 + 32.0:.1f}"
            if kind == "kg_to_lb":
                return f"{val * 2.20462:.2f}"
            if kind == "hr_to_sec":
                return str(int(round(val * 3600)))
            return f"error: unknown conversion {kind}"
        if name == "string_stats":
            text = str(arguments["text"])
            return f"chars={len(text)},words={len(text.split())}"
        return f"error: unknown tool {name}"
    except Exception as exc:
        return f"error: {exc}"


# ------------------------------------------------------------------
# 1. Multi-Hop State Tracking (Looped vs Non-Looped Reasoning Probe)
# ------------------------------------------------------------------

def generate_multihop_dataset(
    n_samples: int,
    min_hops: int = 3,
    max_hops: int = 6,
    seed: int = 42,
    modulo: int = 10,
) -> list[dict[str, Any]]:
    """Generate multi-hop modular state-tracking problems.

    Example:
        Prompt: ``STATE: x0=4; x1=(x0+3)%10; x2=(x1*2+5)%10; x3=(x2+7)%10; QUERY x3=``
        Answer: ``6``

    Crucially, solving ``H`` sequential dependencies in a single forward pass without CoT
    requires at least ``O(H)`` effective sequential layers — making this a razor-sharp
    probe of Looped vs. Non-Looped depth and test-time loop scaling!
    """
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for _ in range(n_samples):
        hops = rng.randint(min_hops, max_hops)
        val = rng.randint(0, modulo - 1)
        parts = [f"x0={val}"]
        for h in range(1, hops + 1):
            op_kind = rng.choice(["add", "sub", "mul_add"])
            a = rng.randint(1, modulo - 1)
            if op_kind == "add":
                val = (val + a) % modulo
                parts.append(f"x{h}=(x{h-1}+{a})%{modulo}")
            elif op_kind == "sub":
                val = (val - a) % modulo
                parts.append(f"x{h}=(x{h-1}-{a})%{modulo}")
            else:
                m = rng.choice([2, 3, 7])
                val = (val * m + a) % modulo
                parts.append(f"x{h}=(x{h-1}*{m}+{a})%{modulo}")
        prompt = "STATE: " + "; ".join(parts) + f"; QUERY x{hops}="
        items.append({"prompt": prompt, "answer": str(val), "hops": hops})
    return items


# ------------------------------------------------------------------
# 2. Associative Key-Value Recall / Needle-in-a-Haystack
# ------------------------------------------------------------------

_DISTRACTOR_WORDS = [
    "river", "mountain", "planet", "signal", "matrix", "vector", "garden", "engine",
    "beacon", "crystal", "harbor", "forest", "bridge", "kernel", "tensor", "photon",
    "fabric", "aurora", "cipher", "summit", "meadow", "canyon", "nebula", "prism",
]


def generate_recall_dataset(
    n_samples: int,
    n_pairs: int = 8,
    distractor_len: int = 24,
    seed: int = 123,
) -> list[dict[str, Any]]:
    """Generate key-value needle retrieval prompts with distractor filler."""
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for _ in range(n_samples):
        keys = [f"K{i}{rng.choice('ABCDEFGH')}" for i in range(n_pairs)]
        vals = [str(rng.randint(10, 99)) for _ in range(n_pairs)]
        pairs = list(zip(keys, vals))
        rng.shuffle(pairs)
        target_k, target_v = rng.choice(pairs)

        segments = ["MEMORY:"]
        for k, v in pairs:
            filler = " ".join(rng.choices(_DISTRACTOR_WORDS, k=max(2, distractor_len // n_pairs)))
            segments.append(f"[{k}:{v}] {filler}.")
        prompt = " ".join(segments) + f" RECALL {target_k}="
        items.append({"prompt": prompt, "answer": target_v, "n_pairs": n_pairs})
    return items


# ------------------------------------------------------------------
# 3. Structured System + Thinking + Tool-Call SFT Dataset
# ------------------------------------------------------------------

SYSTEM_PROMPT_DEFAULT = (
    "You are DeepKedi, a multipurpose reasoning assistant. "
    "Think step-by-step inside <|think|> tags and call tools when exact computation helps."
)


def generate_tool_sft_dataset(n_samples: int = 600, seed: int = 77) -> list[dict[str, Any]]:
    """Generate diverse multi-turn SFT examples exercising system prompts, thinking, and tools."""
    rng = random.Random(seed)
    examples: list[dict[str, Any]] = []

    for i in range(n_samples):
        task_type = i % 4

        if task_type == 0:
            # Multi-turn calculator tool call
            a, b = rng.randint(12, 99), rng.randint(12, 99)
            c = rng.randint(5, 50)
            op = rng.choice(["+", "-"])
            expr = f"{a} * {b} {op} {c}"
            ans = execute_tool("calculator", {"expr": expr})
            msgs = [
                Message(role="system", content=SYSTEM_PROMPT_DEFAULT),
                Message(role="user", content=f"Compute {expr} exactly."),
                Message(
                    role="assistant",
                    thinking=f"The user wants the exact value of {expr}. I should use the calculator tool.",
                    tool_calls=[ToolCall(name="calculator", arguments={"expr": expr})],
                ),
                Message(role="tool", tool_name="calculator", content=ans),
                Message(
                    role="assistant",
                    thinking=f"The calculator returned {ans}. I can now state the final answer clearly.",
                    content=f"The exact answer is {ans}.",
                ),
            ]
            examples.append({"messages": msgs, "tools": TOOL_DEFINITIONS, "answer": ans})

        elif task_type == 1:
            # Unit conversion tool call
            kind = rng.choice(["km_to_mi", "c_to_f", "kg_to_lb", "hr_to_sec"])
            val = rng.randint(2, 120)
            prompts = {
                "km_to_mi": f"Convert {val} kilometers to miles.",
                "c_to_f": f"Convert {val} degrees Celsius to Fahrenheit.",
                "kg_to_lb": f"Convert {val} kilograms to pounds.",
                "hr_to_sec": f"How many seconds are in {val} hours?",
            }
            ans = execute_tool("unit_convert", {"value": val, "kind": kind})
            msgs = [
                Message(role="system", content=SYSTEM_PROMPT_DEFAULT),
                Message(role="user", content=prompts[kind]),
                Message(
                    role="assistant",
                    thinking=f"I should call unit_convert with value={val} and kind={kind}.",
                    tool_calls=[ToolCall(name="unit_convert", arguments={"value": val, "kind": kind})],
                ),
                Message(role="tool", tool_name="unit_convert", content=ans),
                Message(
                    role="assistant",
                    thinking=f"The converted result is {ans}.",
                    content=f"Result: {ans}.",
                ),
            ]
            examples.append({"messages": msgs, "tools": TOOL_DEFINITIONS, "answer": ans})

        elif task_type == 2:
            # Pure thinking without needing a tool (teaches selective tool use!)
            a, b = rng.randint(2, 25), rng.randint(2, 25)
            total = a + b
            msgs = [
                Message(role="system", content=SYSTEM_PROMPT_DEFAULT),
                Message(role="user", content=f"What is {a} + {b}? Answer without calling a tool."),
                Message(
                    role="assistant",
                    thinking=f"Simple addition: {a} + {b} = {total}. No tool needed.",
                    content=f"The answer is {total}.",
                ),
            ]
            examples.append({"messages": msgs, "tools": TOOL_DEFINITIONS, "answer": str(total)})

        else:
            # String stats tool call
            words = rng.sample(_DISTRACTOR_WORDS, k=rng.randint(3, 6))
            phrase = " ".join(words)
            ans = execute_tool("string_stats", {"text": phrase})
            msgs = [
                Message(role="system", content=SYSTEM_PROMPT_DEFAULT),
                Message(role="user", content=f"Count the characters and words in: '{phrase}'"),
                Message(
                    role="assistant",
                    thinking="I will use string_stats to get exact character and word counts.",
                    tool_calls=[ToolCall(name="string_stats", arguments={"text": phrase})],
                ),
                Message(role="tool", tool_name="string_stats", content=ans),
                Message(
                    role="assistant",
                    thinking=f"string_stats returned {ans}.",
                    content=f"Stats: {ans}.",
                ),
            ]
            examples.append({"messages": msgs, "tools": TOOL_DEFINITIONS, "answer": ans})

    return examples


def generate_grpo_math_tool_prompts(n_samples: int = 128, seed: int = 999) -> list[dict[str, Any]]:
    """Generate verifiable prompts for GRPO RL (rewarding thinking format + tool/answer accuracy)."""
    rng = random.Random(seed)
    prompts: list[dict[str, Any]] = []
    for i in range(n_samples):
        if i % 2 == 0:
            a, b = rng.randint(10, 40), rng.randint(10, 40)
            expr = f"{a} * {b}"
            ans = str(a * b)
            msgs = [
                Message(role="system", content=SYSTEM_PROMPT_DEFAULT),
                Message(role="user", content=f"Compute {expr} exactly."),
            ]
            prompts.append(
                {
                    "messages": msgs,
                    "tools": TOOL_DEFINITIONS,
                    "expected_tool": "calculator",
                    "expected_expr": expr,
                    "expected_answer": ans,
                    "task_type": "tool_math",
                }
            )
        else:
            a, b = rng.randint(3, 30), rng.randint(3, 30)
            ans = str(a + b)
            msgs = [
                Message(role="system", content=SYSTEM_PROMPT_DEFAULT),
                Message(role="user", content=f"What is {a} + {b}? Answer without calling a tool."),
            ]
            prompts.append(
                {
                    "messages": msgs,
                    "tools": TOOL_DEFINITIONS,
                    "expected_tool": None,
                    "expected_expr": None,
                    "expected_answer": ans,
                    "task_type": "direct_math",
                }
            )
    return prompts
