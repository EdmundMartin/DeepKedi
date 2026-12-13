"""Stream real pretraining corpora (FineWeb-Edu) into fast memmap binary token shards.

Tracks exact UTF-8 byte counts alongside token counts so every benchmark can report
tokenizer-invariant Bits-Per-Byte (BPB) in addition to token-level cross-entropy loss.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator
import json
import math

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

from deepkedi.tokenizer import DeepKediTokenizer, train_deepkedi_bpe


@dataclass
class ShardMetadata:
    dataset_name: str
    dataset_config: str | None
    vocab_size: int
    dtype: str
    train_tokens: int
    val_tokens: int
    train_bytes: int
    val_bytes: int
    bytes_per_token: float
    tokenizer_dir: str

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ShardMetadata":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def load_shard_metadata(shard_dir: str | Path) -> ShardMetadata:
    return ShardMetadata.load(Path(shard_dir) / "meta.json")


def _stream_hf_texts(
    dataset_name: str = "HuggingFaceFW/fineweb-edu",
    dataset_config: str | None = "sample-10BT",
    split: str = "train",
    text_field: str = "text",
) -> Iterator[str]:
    ds = load_dataset(dataset_name, name=dataset_config, split=split, streaming=True)
    for row in ds:
        txt = row.get(text_field, "")
        if txt and len(txt) >= 64:
            yield txt


def build_fineweb_shards(
    output_dir: str | Path,
    target_train_tokens: int = 12_000_000,
    target_val_tokens: int = 600_000,
    tokenizer_path: str | Path | None = None,
    train_bpe_vocab_size: int = 16384,
    bpe_train_docs: int = 12_000,
    dataset_name: str = "HuggingFaceFW/fineweb-edu",
    dataset_config: str | None = "sample-10BT",
) -> tuple[ShardMetadata, DeepKediTokenizer]:
    """Stream FineWeb-Edu, optionally train a DeepKedi BPE tokenizer, and write binary shards.

    Writes:
      - ``<output_dir>/train.bin`` (uint16 or uint32 memmap token stream)
      - ``<output_dir>/val.bin``
      - ``<output_dir>/meta.json``
      - ``<output_dir>/tokenizer/`` (if custom BPE was trained)
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok_dir = out / "tokenizer"

    # 1. Load or train tokenizer
    if tokenizer_path is not None:
        tokenizer = DeepKediTokenizer.from_pretrained(tokenizer_path)
        tokenizer.save(tok_dir)
    elif (tok_dir / "tokenizer.json").exists():
        tokenizer = DeepKediTokenizer.from_pretrained(tok_dir)
    else:
        print(f"[DeepKedi] Streaming {bpe_train_docs:,} docs from {dataset_name} ({dataset_config}) to train BPE ({train_bpe_vocab_size} vocab)...")
        docs: list[str] = []
        stream = _stream_hf_texts(dataset_name, dataset_config)
        for doc in tqdm(stream, total=bpe_train_docs, desc="Collecting BPE corpus"):
            docs.append(doc)
            if len(docs) >= bpe_train_docs:
                break
        tokenizer = train_deepkedi_bpe(
            docs,
            output_dir=tok_dir,
            vocab_size=train_bpe_vocab_size,
            min_frequency=2,
            length=len(docs),
        )
        print(f"[DeepKedi] Trained custom BPE tokenizer: vocab_size={tokenizer.vocab_size}")

    np_dtype = np.uint16 if tokenizer.vocab_size < 65535 else np.uint32
    eos_id = tokenizer.eos_id

    # 2. Stream documents -> deterministic val split (first target_val_tokens), then train split
    print(
        f"[DeepKedi] Tokenizing {target_val_tokens:,} val + {target_train_tokens:,} train tokens "
        f"from {dataset_name} ({dataset_config})..."
    )
    stream = _stream_hf_texts(dataset_name, dataset_config)

    val_buf: list[int] = []
    val_bytes = 0
    train_chunks: list[np.ndarray] = []
    train_count = 0
    train_bytes = 0
    local_buf: list[int] = []

    pbar = tqdm(total=target_val_tokens + target_train_tokens, unit="tok", desc="Building shards")

    for doc in stream:
        ids = tokenizer.encode(doc, add_special_tokens=False)
        ids.append(eos_id)
        doc_bytes = len(doc.encode("utf-8"))

        if len(val_buf) < target_val_tokens:
            val_buf.extend(ids)
            val_bytes += doc_bytes
            pbar.update(len(ids))
            continue

        local_buf.extend(ids)
        train_bytes += doc_bytes
        train_count += len(ids)
        pbar.update(len(ids))

        if len(local_buf) >= 500_000:
            train_chunks.append(np.asarray(local_buf, dtype=np_dtype))
            local_buf.clear()

        if train_count >= target_train_tokens:
            break

    pbar.close()

    if local_buf:
        train_chunks.append(np.asarray(local_buf, dtype=np_dtype))
        local_buf.clear()

    val_arr = np.asarray(val_buf[:target_val_tokens], dtype=np_dtype)
    if len(val_buf) > target_val_tokens:
        # Proportionally scale val_bytes to match exact truncated token length
        val_bytes = int(val_bytes * (target_val_tokens / len(val_buf)))

    train_arr = np.concatenate(train_chunks) if train_chunks else np.empty(0, dtype=np_dtype)
    if len(train_arr) > target_train_tokens:
        train_bytes = int(train_bytes * (target_train_tokens / len(train_arr)))
        train_arr = train_arr[:target_train_tokens]

    # Write raw binary memmap files
    val_arr.tofile(out / "val.bin")
    train_arr.tofile(out / "train.bin")

    total_toks = max(len(train_arr) + len(val_arr), 1)
    total_bytes = max(train_bytes + val_bytes, 1)
    bpt = total_bytes / total_toks

    meta = ShardMetadata(
        dataset_name=dataset_name,
        dataset_config=dataset_config,
        vocab_size=tokenizer.vocab_size,
        dtype=np.dtype(np_dtype).name,
        train_tokens=int(len(train_arr)),
        val_tokens=int(len(val_arr)),
        train_bytes=int(train_bytes),
        val_bytes=int(val_bytes),
        bytes_per_token=float(bpt),
        tokenizer_dir=str(tok_dir),
    )
    meta.save(out / "meta.json")
    print(
        f"[DeepKedi] Saved shards to {out}: train={meta.train_tokens:,} tok, "
        f"val={meta.val_tokens:,} tok, bytes/tok={meta.bytes_per_token:.3f}"
    )
    return meta, tokenizer


def loss_to_bpb(ce_loss_nats: float, bytes_per_token: float) -> float:
    """Convert natural-log cross-entropy loss (nats/token) to tokenizer-invariant Bits-Per-Byte."""
    return (ce_loss_nats / math.log(2.0)) / max(bytes_per_token, 1e-6)
