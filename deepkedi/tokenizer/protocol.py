"""Universal tokenizer-agnostic protocol for System Prompts, Thinking, and Tool Calls.

Works identically with:
  1. Custom DeepKedi BPE tokenizers (loaded from ``tokenizer.json`` via ``tokenizers``).
  2. Any HuggingFace ``PreTrainedTokenizer`` / ``PreTrainedTokenizerFast`` (e.g., Qwen,
     Llama, GPT-2, Gemma, Mistral), automatically registering missing canonical special
     tokens while preserving existing vocabulary IDs.

Wire format (ChatML-inspired, unambiguous, RL-friendly):
    <|bos|><|im_start|>system
    {system_prompt}
    <|tools|>
    [{"name": "...", "description": "...", "parameters": {...}}]
    <|/tools|><|im_end|>
    <|im_start|>user
    {user_message}<|im_end|>
    <|im_start|>assistant
    <|think|>
    {reasoning_trace}
    <|/think|>
    <|tool_call|>
    {"name": "calculator", "arguments": {"expr": "17 * 23"}}
    <|/tool_call|><|im_end|>
    <|im_start|>tool
    <|tool_response|>
    {"name": "calculator", "output": "391"}
    <|/tool_response|><|im_end|>
    <|im_start|>assistant
    <|think|>
    The calculator returned 391.
    <|/think|>
    17 times 23 equals 391.<|im_end|><|eos|>
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence
import json
import re

from tokenizers import Tokenizer as HFTokenizersBackend
from transformers import AutoTokenizer, PreTrainedTokenizerBase, PreTrainedTokenizerFast


# Canonical DeepKedi special tokens (ordered deterministically for custom BPE IDs)
SPECIAL_TOKENS: dict[str, str] = {
    "pad": "<|pad|>",
    "bos": "<|bos|>",
    "eos": "<|eos|>",
    "im_start": "<|im_start|>",
    "im_end": "<|im_end|>",
    "think_start": "<|think|>",
    "think_end": "<|/think|>",
    "tools_start": "<|tools|>",
    "tools_end": "<|/tools|>",
    "tool_call_start": "<|tool_call|>",
    "tool_call_end": "<|/tool_call|>",
    "tool_response_start": "<|tool_response|>",
    "tool_response_end": "<|/tool_response|>",
}

ORDERED_SPECIAL_TOKENS: list[str] = list(SPECIAL_TOKENS.values())


@dataclass
class ToolDefinition:
    """JSON-Schema tool specification injected into the system prompt."""

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


@dataclass
class ToolCall:
    """Structured tool invocation emitted by the assistant."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    call_id: str | None = None

    def to_json(self) -> str:
        payload: dict[str, Any] = {"name": self.name, "arguments": self.arguments}
        if self.call_id is not None:
            payload["id"] = self.call_id
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


@dataclass
class Message:
    """Single conversation turn supporting system, user, assistant, and tool roles."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    thinking: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_name: str | None = None  # Used when role == "tool"
    tool_call_id: str | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Message":
        tcs = [
            tc if isinstance(tc, ToolCall) else ToolCall(**tc)
            for tc in d.get("tool_calls", [])
        ]
        return cls(
            role=d["role"],
            content=d.get("content", ""),
            thinking=d.get("thinking"),
            tool_calls=tcs,
            tool_name=d.get("tool_name"),
            tool_call_id=d.get("tool_call_id"),
        )


@dataclass
class ParsedAssistantTurn:
    """Deterministic parse of a raw assistant generation (for inference & GRPO RL)."""

    thinking: str | None
    tool_calls: list[ToolCall]
    content: str
    raw_text: str
    format_valid: bool
    format_errors: list[str] = field(default_factory=list)


_THINK_RE = re.compile(
    re.escape(SPECIAL_TOKENS["think_start"])
    + r"(.*?)"
    + re.escape(SPECIAL_TOKENS["think_end"]),
    re.DOTALL,
)
_TOOL_CALL_RE = re.compile(
    re.escape(SPECIAL_TOKENS["tool_call_start"])
    + r"(.*?)"
    + re.escape(SPECIAL_TOKENS["tool_call_end"]),
    re.DOTALL,
)


def parse_assistant_output(raw_text: str) -> ParsedAssistantTurn:
    """Parse an assistant completion into thinking, tool calls, and final answer.

    Also performs strict structural validation so RL reward functions can reward
    or penalize malformed thinking/tool tags cleanly.
    """
    errors: list[str] = []
    text = raw_text

    # Trim trailing end-of-turn or EOS markers if present
    for stop_tok in (SPECIAL_TOKENS["im_end"], SPECIAL_TOKENS["eos"]):
        if stop_tok in text:
            text = text.split(stop_tok, 1)[0]

    # Validate tag balance
    n_ts = text.count(SPECIAL_TOKENS["think_start"])
    n_te = text.count(SPECIAL_TOKENS["think_end"])
    if n_ts != n_te:
        errors.append(f"unbalanced_think_tags:{n_ts}:{n_te}")
    if n_ts > 1:
        errors.append(f"multiple_think_blocks:{n_ts}")

    n_cs = text.count(SPECIAL_TOKENS["tool_call_start"])
    n_ce = text.count(SPECIAL_TOKENS["tool_call_end"])
    if n_cs != n_ce:
        errors.append(f"unbalanced_tool_call_tags:{n_cs}:{n_ce}")

    # Extract thinking
    thinking: str | None = None
    think_match = _THINK_RE.search(text)
    if think_match:
        thinking = think_match.group(1).strip()

    # Extract tool calls
    tool_calls: list[ToolCall] = []
    for match in _TOOL_CALL_RE.finditer(text):
        body = match.group(1).strip()
        try:
            obj = json.loads(body)
            if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not obj["name"].strip():
                errors.append("invalid_tool_call_schema")
                continue
            args = obj.get("arguments", {})
            if not isinstance(args, dict):
                errors.append("invalid_tool_arguments_type")
                continue
            tool_calls.append(
                ToolCall(
                    name=obj["name"].strip(),
                    arguments=args,
                    call_id=obj.get("id"),
                )
            )
        except json.JSONDecodeError:
            errors.append("invalid_tool_call_json")

    # Strip thinking and tool call blocks to obtain user-visible content
    remainder = _THINK_RE.sub("", text)
    remainder = _TOOL_CALL_RE.sub("", remainder)
    # Check for stray unclosed special tags
    for key in ("think_start", "think_end", "tool_call_start", "tool_call_end"):
        if SPECIAL_TOKENS[key] in remainder:
            errors.append(f"stray_tag:{key}")
    content = remainder.strip()

    return ParsedAssistantTurn(
        thinking=thinking,
        tool_calls=tool_calls,
        content=content,
        raw_text=raw_text,
        format_valid=(len(errors) == 0),
        format_errors=errors,
    )


class DeepKediTokenizer:
    """Unified wrapper that equips ANY tokenizer with DeepKedi's chat/think/tool protocol.

    Usage:
        # From custom DeepKedi BPE file:
        tok = DeepKediTokenizer.from_bpe_file("artifacts/tokenizer/tokenizer.json")
        # From ANY HuggingFace pretrained tokenizer (Qwen, Llama, GPT-2, etc.):
        tok = DeepKediTokenizer.from_pretrained("gpt2")
    """

    def __init__(self, hf_tokenizer: PreTrainedTokenizerBase) -> None:
        self._tok = hf_tokenizer
        self.num_added_special_tokens = self._ensure_special_tokens()

    def _ensure_special_tokens(self) -> int:
        vocab = self._tok.get_vocab()
        missing = [t for t in ORDERED_SPECIAL_TOKENS if t not in vocab]
        added = 0
        if missing:
            existing_extra = list(getattr(self._tok, "additional_special_tokens", None) or [])
            try:
                added = self._tok.add_special_tokens(
                    {"additional_special_tokens": list(dict.fromkeys(existing_extra + missing))},
                    replace_additional_special_tokens=False,
                )
            except TypeError:
                added = self._tok.add_special_tokens(
                    {"additional_special_tokens": list(dict.fromkeys(existing_extra + missing))}
                )
        # Ensure pad/bos/eos attributes point to valid IDs
        self._tok.pad_token = SPECIAL_TOKENS["pad"]
        self._tok.bos_token = SPECIAL_TOKENS["bos"]
        self._tok.eos_token = SPECIAL_TOKENS["eos"]
        return added

    @classmethod
    def from_pretrained(cls, name_or_path: str | Path, **kwargs: Any) -> "DeepKediTokenizer":
        path = Path(name_or_path)
        if path.is_file() and path.suffix == ".json":
            return cls.from_bpe_file(path)
        if path.is_dir() and (path / "tokenizer.json").exists() and not (path / "tokenizer_config.json").exists():
            return cls.from_bpe_file(path / "tokenizer.json")
        hf_tok = AutoTokenizer.from_pretrained(str(name_or_path), **kwargs)
        return cls(hf_tok)

    @classmethod
    def from_bpe_file(cls, tokenizer_json_path: str | Path) -> "DeepKediTokenizer":
        backend = HFTokenizersBackend.from_file(str(tokenizer_json_path))
        hf_tok = PreTrainedTokenizerFast(
            tokenizer_object=backend,
            bos_token=SPECIAL_TOKENS["bos"],
            eos_token=SPECIAL_TOKENS["eos"],
            pad_token=SPECIAL_TOKENS["pad"],
            additional_special_tokens=[
                t for t in ORDERED_SPECIAL_TOKENS
                if t not in {SPECIAL_TOKENS["pad"], SPECIAL_TOKENS["bos"], SPECIAL_TOKENS["eos"]}
            ],
        )
        return cls(hf_tok)

    def save(self, save_dir: str | Path) -> None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        self._tok.save_pretrained(str(save_dir))

    @property
    def backend(self) -> PreTrainedTokenizerBase:
        return self._tok

    @property
    def vocab_size(self) -> int:
        return len(self._tok)

    def token_id(self, key: str) -> int:
        tok_str = SPECIAL_TOKENS[key] if key in SPECIAL_TOKENS else key
        tid = self._tok.convert_tokens_to_ids(tok_str)
        if tid is None or tid < 0:
            raise KeyError(f"Special token {tok_str!r} not found in tokenizer vocabulary")
        return int(tid)

    @property
    def pad_id(self) -> int:
        return self.token_id("pad")

    @property
    def bos_id(self) -> int:
        return self.token_id("bos")

    @property
    def eos_id(self) -> int:
        return self.token_id("eos")

    @property
    def im_start_id(self) -> int:
        return self.token_id("im_start")

    @property
    def im_end_id(self) -> int:
        return self.token_id("im_end")

    @property
    def think_start_id(self) -> int:
        return self.token_id("think_start")

    @property
    def think_end_id(self) -> int:
        return self.token_id("think_end")

    @property
    def tool_call_start_id(self) -> int:
        return self.token_id("tool_call_start")

    @property
    def tool_call_end_id(self) -> int:
        return self.token_id("tool_call_end")

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(self._tok.encode(text, add_special_tokens=add_special_tokens))

    def encode_batch(self, texts: Sequence[str], add_special_tokens: bool = False) -> list[list[int]]:
        """Parallel multi-threaded Rust batch encoding (10x-17x faster than looping .encode)."""
        if not texts:
            return []
        rust_backend = getattr(self._tok, "_tokenizer", None)
        if rust_backend is not None and hasattr(rust_backend, "encode_batch"):
            encs = rust_backend.encode_batch(list(texts), add_special_tokens=add_special_tokens)
            return [e.ids for e in encs]
        return [self.encode(t, add_special_tokens=add_special_tokens) for t in texts]

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return self._tok.decode(list(token_ids), skip_special_tokens=skip_special_tokens)

    # ------------------------------------------------------------------
    # Structured Formatting (System Prompts + Thinking + Tool Calling)
    # ------------------------------------------------------------------

    def format_system_block(
        self,
        system_prompt: str = "",
        tools: Sequence[ToolDefinition | dict[str, Any]] | None = None,
    ) -> str:
        parts: list[str] = []
        if system_prompt:
            parts.append(system_prompt.strip())
        if tools:
            tool_dicts = [
                t.to_dict() if isinstance(t, ToolDefinition) else t for t in tools
            ]
            tools_json = json.dumps(tool_dicts, ensure_ascii=False, separators=(",", ":"))
            parts.append(
                f"{SPECIAL_TOKENS['tools_start']}\n{tools_json}\n{SPECIAL_TOKENS['tools_end']}"
            )
        return "\n".join(parts)

    def format_assistant_body(self, msg: Message) -> str:
        parts: list[str] = []
        if msg.thinking is not None:
            parts.append(
                f"{SPECIAL_TOKENS['think_start']}\n{msg.thinking.strip()}\n{SPECIAL_TOKENS['think_end']}"
            )
        for tc in msg.tool_calls:
            parts.append(
                f"{SPECIAL_TOKENS['tool_call_start']}\n{tc.to_json()}\n{SPECIAL_TOKENS['tool_call_end']}"
            )
        if msg.content:
            parts.append(msg.content)
        return "\n".join(parts)

    def format_tool_body(self, msg: Message) -> str:
        payload: dict[str, Any] = {"output": msg.content}
        if msg.tool_name:
            payload["name"] = msg.tool_name
        if msg.tool_call_id:
            payload["id"] = msg.tool_call_id
        body_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        return f"{SPECIAL_TOKENS['tool_response_start']}\n{body_json}\n{SPECIAL_TOKENS['tool_response_end']}"

    def render_chat(
        self,
        messages: Sequence[Message | dict[str, Any]],
        tools: Sequence[ToolDefinition | dict[str, Any]] | None = None,
        add_generation_prompt: bool = False,
        prefill_thinking: bool = False,
        add_bos: bool = True,
        add_eos: bool = False,
    ) -> str:
        """Render a multi-turn conversation into the canonical DeepKedi wire string."""
        msgs = [m if isinstance(m, Message) else Message.from_dict(m) for m in messages]
        chunks: list[str] = []
        if add_bos:
            chunks.append(SPECIAL_TOKENS["bos"])

        # Handle tools injection even if no explicit system message was provided
        has_system = any(m.role == "system" for m in msgs)
        if tools and not has_system:
            sys_body = self.format_system_block("", tools=tools)
            chunks.append(
                f"{SPECIAL_TOKENS['im_start']}system\n{sys_body}{SPECIAL_TOKENS['im_end']}\n"
            )

        for idx, msg in enumerate(msgs):
            if msg.role == "system":
                sys_body = self.format_system_block(msg.content, tools=tools if idx == 0 else None)
                chunks.append(
                    f"{SPECIAL_TOKENS['im_start']}system\n{sys_body}{SPECIAL_TOKENS['im_end']}\n"
                )
            elif msg.role == "user":
                chunks.append(
                    f"{SPECIAL_TOKENS['im_start']}user\n{msg.content}{SPECIAL_TOKENS['im_end']}\n"
                )
            elif msg.role == "assistant":
                body = self.format_assistant_body(msg)
                chunks.append(
                    f"{SPECIAL_TOKENS['im_start']}assistant\n{body}{SPECIAL_TOKENS['im_end']}\n"
                )
            elif msg.role == "tool":
                body = self.format_tool_body(msg)
                chunks.append(
                    f"{SPECIAL_TOKENS['im_start']}tool\n{body}{SPECIAL_TOKENS['im_end']}\n"
                )
            else:
                raise ValueError(f"Unsupported role: {msg.role!r}")

        if add_generation_prompt:
            prefix = f"{SPECIAL_TOKENS['im_start']}assistant\n"
            if prefill_thinking:
                prefix += f"{SPECIAL_TOKENS['think_start']}\n"
            chunks.append(prefix)
        elif add_eos:
            chunks.append(SPECIAL_TOKENS["eos"])

        return "".join(chunks)

    def encode_sft_example(
        self,
        messages: Sequence[Message | dict[str, Any]],
        tools: Sequence[ToolDefinition | dict[str, Any]] | None = None,
        max_length: int | None = None,
        train_on_thinking: bool = True,
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> dict[str, list[int]]:
        """Encode a multi-turn conversation with exact assistant-only SFT loss masking.

        Returns:
            ``{"input_ids": [...], "labels": [...], "loss_mask": [...]}``
            where ``labels[i] == -100`` for all non-assistant tokens (system, user,
            tool responses, and assistant turn headers) and equals ``input_ids[i]``
            on assistant response/thinking/tool-call tokens plus ``<|im_end|>``.
        """
        msgs = [m if isinstance(m, Message) else Message.from_dict(m) for m in messages]
        input_ids: list[int] = []
        labels: list[int] = []

        def _append(text: str, supervise: bool) -> None:
            toks = self.encode(text, add_special_tokens=False)
            input_ids.extend(toks)
            if supervise:
                labels.extend(toks)
            else:
                labels.extend([-100] * len(toks))

        if add_bos:
            _append(SPECIAL_TOKENS["bos"], supervise=False)

        has_system = any(m.role == "system" for m in msgs)
        if tools and not has_system:
            sys_body = self.format_system_block("", tools=tools)
            _append(
                f"{SPECIAL_TOKENS['im_start']}system\n{sys_body}{SPECIAL_TOKENS['im_end']}\n",
                supervise=False,
            )

        for idx, msg in enumerate(msgs):
            if msg.role == "system":
                sys_body = self.format_system_block(msg.content, tools=tools if idx == 0 else None)
                _append(
                    f"{SPECIAL_TOKENS['im_start']}system\n{sys_body}{SPECIAL_TOKENS['im_end']}\n",
                    supervise=False,
                )
            elif msg.role == "user":
                _append(
                    f"{SPECIAL_TOKENS['im_start']}user\n{msg.content}{SPECIAL_TOKENS['im_end']}\n",
                    supervise=False,
                )
            elif msg.role == "tool":
                body = self.format_tool_body(msg)
                _append(
                    f"{SPECIAL_TOKENS['im_start']}tool\n{body}{SPECIAL_TOKENS['im_end']}\n",
                    supervise=False,
                )
            elif msg.role == "assistant":
                # Header is NOT supervised
                _append(f"{SPECIAL_TOKENS['im_start']}assistant\n", supervise=False)
                # Body IS supervised (with optional masking of thinking block)
                if msg.thinking is not None:
                    think_str = (
                        f"{SPECIAL_TOKENS['think_start']}\n{msg.thinking.strip()}\n{SPECIAL_TOKENS['think_end']}"
                    )
                    if msg.tool_calls or msg.content:
                        think_str += "\n"
                    _append(think_str, supervise=train_on_thinking)

                for tc_idx, tc in enumerate(msg.tool_calls):
                    tc_str = (
                        f"{SPECIAL_TOKENS['tool_call_start']}\n{tc.to_json()}\n{SPECIAL_TOKENS['tool_call_end']}"
                    )
                    if tc_idx < len(msg.tool_calls) - 1 or msg.content:
                        tc_str += "\n"
                    _append(tc_str, supervise=True)

                if msg.content:
                    _append(msg.content, supervise=True)

                # Supervise <|im_end|> so the model learns when to stop its turn
                _append(SPECIAL_TOKENS["im_end"], supervise=True)
                _append("\n", supervise=False)
            else:
                raise ValueError(f"Unsupported role: {msg.role!r}")

        if add_eos:
            _append(SPECIAL_TOKENS["eos"], supervise=True)

        if max_length is not None and len(input_ids) > max_length:
            input_ids = input_ids[:max_length]
            labels = labels[:max_length]

        loss_mask = [0 if y == -100 else 1 for y in labels]
        return {"input_ids": input_ids, "labels": labels, "loss_mask": loss_mask}

    def parse_output(self, text_or_ids: str | Sequence[int]) -> ParsedAssistantTurn:
        if not isinstance(text_or_ids, str):
            text = self.decode(text_or_ids, skip_special_tokens=False)
        else:
            text = text_or_ids
        return parse_assistant_output(text)
