"""Unit tests verifying zero-loophole, zero-leakage RLVR verifiers across all 10 domains."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import pytest

from deepkedi.data.rlvr_tasks import (
    compute_rlvr_reward,
    generate_rlvr_eval_suite,
    score_rollouts_batch,
)
from deepkedi.tokenizer import DeepKediTokenizer


@pytest.fixture(scope="module")
def tok() -> DeepKediTokenizer:
    return DeepKediTokenizer.from_pretrained("checkpoints/deepkedi_376m_instruct/tokenizer")


def test_logic_zero_prompt_echo_loophole(tok: DeepKediTokenizer) -> None:
    item = {
        "domain": "logic",
        "subkind": "entity",
        "expected_answer": "Hugo",
        "candidates": ["Hugo", "Bob", "Elena", "Alice"],
        "require_think": True,
    }
    # Prompt-echo bug that previously cheated: mentions Hugo in echoed prompt, answers Elena!
    cheating = "Hugo is taller than Bob. Elena is taller than Alice. Bob is taller than Elena. The tallest is Elena.<|im_end|>"
    r_cheat = compute_rlvr_reward(cheating, item, tok)
    assert r_cheat["task"] == 0.0, f"Prompt echo should NOT get task reward, got {r_cheat}"

    # Echoing multiple names in final sentence also gets 0.0
    ambig = "<|think|>Checking Hugo and Elena.<|/think|>\nHugo is taller than Elena.<|im_end|>"
    r_ambig = compute_rlvr_reward(ambig, item, tok)
    assert r_ambig["task"] == 0.0, f"Ambiguous final sentence should NOT get reward, got {r_ambig}"

    # Clean correct answer gets full 1.0
    clean = "<|think|>Hugo > Bob > Elena > Alice, so Hugo is tallest.<|/think|>\nAnswer: Hugo<|im_end|>"
    r_ok = compute_rlvr_reward(clean, item, tok)
    assert r_ok["task"] == 0.80 and r_ok["total"] == 1.0, f"Expected 1.0, got {r_ok}"


def test_truncation_guard(tok: DeepKediTokenizer) -> None:
    item = {
        "domain": "math",
        "expected_answer": "42",
        "require_think": True,
    }
    # No <|im_end|> / <|eos|> -> truncated -> hard cap at 0.15
    trunc = "<|think|>6 * 7 = 42.<|/think|>\n\\boxed{42}"
    r = compute_rlvr_reward(trunc, item, tok)
    assert r["total"] <= 0.15, f"Truncated output must be capped <= 0.15, got {r}"

    clean = trunc + "<|im_end|>"
    r2 = compute_rlvr_reward(clean, item, tok)
    assert r2["total"] == 1.0


def test_mc_reasoning_strict_letter(tok: DeepKediTokenizer) -> None:
    item = {
        "domain": "mc_reasoning",
        "expected_letter": "C",
        "valid_letters": ["A", "B", "C", "D"],
        "require_think": True,
    }
    wrong = "<|think|>Option C looks tempting, but actually B is right.<|/think|>\nAnswer: B<|im_end|>"
    assert compute_rlvr_reward(wrong, item, tok)["task"] == 0.0
    right = "<|think|>Eliminating A, B, D leaves C.<|/think|>\nAnswer: C<|im_end|>"
    assert compute_rlvr_reward(right, item, tok)["total"] == 1.0


def test_parallel_code_sandbox_batch(tok: DeepKediTokenizer) -> None:
    item = {
        "domain": "code",
        "test_list": ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"],
        "require_think": False,
    }
    good = "```python\ndef add(a, b):\n    return a + b\n```<|im_end|>"
    bad = "```python\ndef add(a, b):\n    return a - b\n```<|im_end|>"
    syntax_err = "```python\ndef add(a, b)\n    return a + b\n```<|im_end|>"
    with ProcessPoolExecutor(max_workers=2) as ex:
        res = score_rollouts_batch([good, bad, syntax_err], [item, item, item], tok, executor=ex)
    assert res[0]["total"] == 1.0
    assert 0.1 < res[1]["task"] < 0.2  # compiles only
    assert res[2]["task"] == 0.0       # syntax error


def test_all_10_domains_generate_cleanly() -> None:
    suite = generate_rlvr_eval_suite(per_domain=2, seed=77)
    domains = {x["domain"] for x in suite}
    expected = {"code", "math", "mc_reasoning", "ifeval", "reading", "code_debug", "logic", "tool", "extract", "verify"}
    assert domains == expected, f"Missing domains: {expected - domains}"
    assert len(suite) == 20
