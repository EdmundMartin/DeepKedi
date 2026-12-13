"""Tests for DeepKedi tokenizer-agnostic System/Thinking/Tool protocol & BPE trainer."""

from __future__ import annotations

from pathlib import Path
import pytest

from deepkedi.tokenizer import (
    SPECIAL_TOKENS,
    DeepKediTokenizer,
    Message,
    ToolCall,
    ToolDefinition,
    parse_assistant_output,
    train_deepkedi_bpe,
)


SAMPLE_TEXTS = [
    "The quick brown fox jumps over the lazy dog. 12345 + 67890 = 80235.",
    "Looped transformers reuse weights across recurrent depth to solve multi-hop reasoning.",
    "System prompts, chain-of-thought reasoning, and structured tool calls enable agentic LLMs.",
    "def fibonacci(n): return n if n < 2 else fibonacci(n-1) + fibonacci(n-2)",
] * 40


def test_custom_bpe_and_sft_loss_masking(tmp_path: Path) -> None:
    tok = train_deepkedi_bpe(SAMPLE_TEXTS, tmp_path / "tok", vocab_size=512, min_frequency=1)
    assert tok.vocab_size <= 512
    # Every canonical special token must map to a distinct valid ID
    ids = {k: tok.token_id(k) for k in SPECIAL_TOKENS}
    assert len(set(ids.values())) == len(SPECIAL_TOKENS)
    assert tok.pad_id == 0
    assert tok.bos_id == 1
    assert tok.eos_id == 2

    tools = [
        ToolDefinition(
            name="calculator",
            description="Evaluate a math expression",
            parameters={"type": "object", "properties": {"expr": {"type": "string"}}},
        )
    ]
    messages = [
        Message(role="system", content="You are DeepKedi, a careful reasoning assistant."),
        Message(role="user", content="What is 17 * 23?"),
        Message(
            role="assistant",
            thinking="Let's call the calculator tool for 17 * 23.",
            tool_calls=[ToolCall(name="calculator", arguments={"expr": "17 * 23"})],
        ),
        Message(role="tool", tool_name="calculator", content="391"),
        Message(
            role="assistant",
            thinking="The calculator confirmed 391.",
            content="17 * 23 = 391.",
        ),
    ]

    rendered = tok.render_chat(messages, tools=tools, add_eos=True)
    assert SPECIAL_TOKENS["tools_start"] in rendered
    assert SPECIAL_TOKENS["think_start"] in rendered
    assert SPECIAL_TOKENS["tool_call_start"] in rendered
    assert SPECIAL_TOKENS["tool_response_start"] in rendered

    # Check exact SFT loss masking
    enc = tok.encode_sft_example(messages, tools=tools, train_on_thinking=True)
    input_ids = enc["input_ids"]
    labels = enc["labels"]
    assert len(input_ids) == len(labels)
    assert any(y == -100 for y in labels), "System/user/tool tokens must be masked"
    assert any(y != -100 for y in labels), "Assistant tokens must be supervised"

    # Decode ONLY supervised tokens -> must contain thinking, tool_call, final answer, NOT user prompt or tool_response!
    supervised_ids = [tid for tid, y in zip(input_ids, labels) if y != -100]
    supervised_text = tok.decode(supervised_ids, skip_special_tokens=False)
    assert "What is 17 * 23?" not in supervised_text
    assert "You are DeepKedi" not in supervised_text
    assert SPECIAL_TOKENS["tool_response_start"] not in supervised_text
    assert "Let's call the calculator" in supervised_text
    assert "17 * 23 = 391." in supervised_text
    assert SPECIAL_TOKENS["tool_call_start"] in supervised_text

    # Reload from saved HF directory works identically
    reloaded = DeepKediTokenizer.from_pretrained(tmp_path / "tok")
    assert reloaded.vocab_size == tok.vocab_size
    assert reloaded.encode(rendered) == tok.encode(rendered)


def test_mask_thinking_toggle(tmp_path: Path) -> None:
    tok = train_deepkedi_bpe(SAMPLE_TEXTS, tmp_path / "tok2", vocab_size=400, min_frequency=1)
    msgs = [
        Message(role="user", content="Hi"),
        Message(role="assistant", thinking="SECRET_THOUGHT", content="Hello!"),
    ]
    enc_masked = tok.encode_sft_example(msgs, train_on_thinking=False)
    sup_ids = [t for t, y in zip(enc_masked["input_ids"], enc_masked["labels"]) if y != -100]
    sup_text = tok.decode(sup_ids, skip_special_tokens=False)
    assert "SECRET_THOUGHT" not in sup_text
    assert "Hello!" in sup_text


def test_parse_assistant_output_valid_and_invalid() -> None:
    valid = (
        f"{SPECIAL_TOKENS['think_start']}\nCompute 6 * 7.\n{SPECIAL_TOKENS['think_end']}\n"
        f"{SPECIAL_TOKENS['tool_call_start']}\n"
        '{"name":"calculator","arguments":{"expr":"6 * 7"}}\n'
        f"{SPECIAL_TOKENS['tool_call_end']}\n"
        f"Checking now.{SPECIAL_TOKENS['im_end']}"
    )
    parsed = parse_assistant_output(valid)
    assert parsed.format_valid
    assert parsed.thinking == "Compute 6 * 7."
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0].name == "calculator"
    assert parsed.tool_calls[0].arguments == {"expr": "6 * 7"}
    assert parsed.content == "Checking now."

    # Malformed JSON and unclosed think tag
    bad = (
        f"{SPECIAL_TOKENS['think_start']}\nUnclosed thought\n"
        f"{SPECIAL_TOKENS['tool_call_start']}\n{{not valid json}}\n{SPECIAL_TOKENS['tool_call_end']}"
    )
    parsed_bad = parse_assistant_output(bad)
    assert not parsed_bad.format_valid
    assert any("unbalanced_think" in e for e in parsed_bad.format_errors)
    assert any("invalid_tool_call_json" in e for e in parsed_bad.format_errors)
