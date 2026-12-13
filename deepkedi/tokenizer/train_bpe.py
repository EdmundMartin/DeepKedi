"""Train a custom DeepKedi Byte-Level BPE tokenizer with native reasoning & tool tokens.

Uses a modern GPT-4 / Qwen-inspired regex pre-tokenizer that splits digits individually
(strongly improving arithmetic & multi-step reasoning generalization) and reserves
canonical IDs 0..12 for all DeepKedi special tokens.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split
from tokenizers import Regex

from deepkedi.tokenizer.protocol import ORDERED_SPECIAL_TOKENS, DeepKediTokenizer


# Modern LLM pre-tokenization pattern: contractions, words, single digits, punctuation, whitespace
DEEPKEDI_SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def train_deepkedi_bpe(
    text_iterator: Iterable[str],
    output_dir: str | Path,
    vocab_size: int = 16384,
    min_frequency: int = 2,
    length: int | None = None,
) -> DeepKediTokenizer:
    """Train a byte-level BPE tokenizer and save both raw ``tokenizer.json`` and HF wrapper."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer(models.BPE(byte_fallback=True))
    tokenizer.pre_tokenizer = Sequence(
        [
            Split(Regex(DEEPKEDI_SPLIT_PATTERN), behavior="isolated", invert=False),
            ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=ORDERED_SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    def _batch_iter(it: Iterable[str], batch_size: int = 1000) -> Iterator[list[str]]:
        buf: list[str] = []
        for item in it:
            if item:
                buf.append(item)
                if len(buf) >= batch_size:
                    yield buf
                    buf = []
        if buf:
            yield buf

    tokenizer.train_from_iterator(_batch_iter(text_iterator), trainer=trainer, length=length)

    raw_json = output_dir / "tokenizer.json"
    tokenizer.save(str(raw_json))

    wrapped = DeepKediTokenizer.from_bpe_file(raw_json)
    wrapped.save(output_dir)
    return wrapped
