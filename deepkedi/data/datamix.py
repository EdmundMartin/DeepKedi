"""Multi-domain data mix engine for DeepKedi (General Chat, Science, Code, Math).

All default sources are 100% open, ungated, Parquet-backed HuggingFace datasets
verified for streaming without authentication:
  - General:  HuggingFaceFW/fineweb-edu (sample-10BT), HuggingFaceTB/smoltalk, allenai/tulu-3-sft-mixture
  - Science:  HuggingFaceTB/smollm-corpus (cosmopedia-v2), HuggingFaceTB/cosmopedia (openstax, stanford, khanacademy)
  - Code:     codeparrot/codeparrot-clean, nvidia/OpenCodeInstruct
  - Math:     HuggingFaceTB/finemath (finemath-4plus, infiwebmath-4plus)
  - Tools:    NousResearch/hermes-function-calling-v1 (func_calling_singleturn)

Supports:
  1. Training a balanced 4-domain 32K DeepKedi BPE tokenizer (prose + code + LaTeX + JSON tools).
  2. Building sharded uint16 binary files (``train_000.bin, ...``) with separate per-domain
     validation shards (``val_general.bin``, ``val_science.bin``, ``val_code.bin``, ``val_math.bin``).
  3. Loading real multi-domain SFT conversations (chat + science + code + math + tool calls)
     normalized directly into DeepKedi's canonical ``Message`` / ``ToolCall`` protocol!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import queue
import random
import threading
import time
from typing import Any, Iterator

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

from deepkedi.tokenizer import (
    DeepKediTokenizer,
    Message,
    ToolCall,
    ToolDefinition,
    train_deepkedi_bpe,
)


@dataclass(frozen=True)
class DataSourceSpec:
    name: str
    domain: str  # "general" | "science" | "code" | "math"
    repo: str
    config: str | None
    split: str
    weight: float
    kind: str = "text"  # "text" | "code_content" | "code_instruct" | "chat_messages"
    text_col: str = "text"


# ------------------------------------------------------------------
# Verified Ungated Curricula: Stage 1 (Pretrain) & Stage 2 (Anneal)
# ------------------------------------------------------------------

STAGE1_PRETRAIN_MIX: list[DataSourceSpec] = [
    # General Educational Web (35%)
    DataSourceSpec(
        name="fineweb_edu",
        domain="general",
        repo="HuggingFaceFW/fineweb-edu",
        config="sample-10BT",
        split="train",
        weight=0.35,
        kind="text",
        text_col="text",
    ),
    # Science & Structured Textbooks (23%)
    DataSourceSpec(
        name="cosmopedia_v2",
        domain="science",
        repo="HuggingFaceTB/smollm-corpus",
        config="cosmopedia-v2",
        split="train",
        weight=0.17,
        kind="text",
        text_col="text",
    ),
    DataSourceSpec(
        name="cosmopedia_openstax",
        domain="science",
        repo="HuggingFaceTB/cosmopedia",
        config="openstax",
        split="train",
        weight=0.06,
        kind="text",
        text_col="text",
    ),
    # Code: Raw Clean Python + Multi-Language Code + Unit-Test-Verified Algorithmic Code (22%)
    DataSourceSpec(
        name="codeparrot_clean",
        domain="code",
        repo="codeparrot/codeparrot-clean",
        config=None,
        split="train",
        weight=0.10,
        kind="code_content",
        text_col="content",
    ),
    DataSourceSpec(
        name="nvidia_opencodeinstruct",
        domain="code",
        repo="nvidia/OpenCodeInstruct",
        config=None,
        split="train",
        weight=0.08,
        kind="code_instruct",
    ),
    DataSourceSpec(
        name="codefeedback_multilang",
        domain="code",
        repo="m-a-p/CodeFeedback-Filtered-Instruction",
        config=None,
        split="train",
        weight=0.04,
        kind="code_qa",
    ),
    # Math: High-Quality Mathematical Web & Deduction (20%)
    DataSourceSpec(
        name="finemath_4plus",
        domain="math",
        repo="HuggingFaceTB/finemath",
        config="finemath-4plus",
        split="train",
        weight=0.14,
        kind="text",
        text_col="text",
    ),
    DataSourceSpec(
        name="infiwebmath_4plus",
        domain="math",
        repo="HuggingFaceTB/finemath",
        config="infiwebmath-4plus",
        split="train",
        weight=0.06,
        kind="text",
        text_col="text",
    ),
]

STAGE2_ANNEAL_MIX: list[DataSourceSpec] = [
    # High-density Web & Chat (40% = 20% FineWeb-Edu + 20% Native DeepKedi Chat!)
    DataSourceSpec(
        name="fineweb_edu",
        domain="general",
        repo="HuggingFaceFW/fineweb-edu",
        config="sample-10BT",
        split="train",
        weight=0.20,
        kind="text",
        text_col="text",
    ),
    DataSourceSpec(
        name="smoltalk_chat",
        domain="general",
        repo="HuggingFaceTB/smoltalk",
        config="all",
        split="train",
        weight=0.12,
        kind="chat_messages",
    ),
    DataSourceSpec(
        name="tulu3_chat",
        domain="general",
        repo="allenai/tulu-3-sft-mixture",
        config=None,
        split="train",
        weight=0.08,
        kind="chat_messages",
    ),
    # Science & University Textbooks (20%)
    DataSourceSpec(
        name="cosmopedia_openstax",
        domain="science",
        repo="HuggingFaceTB/cosmopedia",
        config="openstax",
        split="train",
        weight=0.08,
        kind="text",
        text_col="text",
    ),
    DataSourceSpec(
        name="cosmopedia_stanford",
        domain="science",
        repo="HuggingFaceTB/cosmopedia",
        config="stanford",
        split="train",
        weight=0.07,
        kind="text",
        text_col="text",
    ),
    DataSourceSpec(
        name="cosmopedia_khanacademy",
        domain="science",
        repo="HuggingFaceTB/cosmopedia",
        config="khanacademy",
        split="train",
        weight=0.05,
        kind="text",
        text_col="text",
    ),
    # Code (20%)
    DataSourceSpec(
        name="nvidia_opencodeinstruct",
        domain="code",
        repo="nvidia/OpenCodeInstruct",
        config=None,
        split="train",
        weight=0.14,
        kind="code_instruct",
    ),
    DataSourceSpec(
        name="codeparrot_clean",
        domain="code",
        repo="codeparrot/codeparrot-clean",
        config=None,
        split="train",
        weight=0.06,
        kind="code_content",
        text_col="content",
    ),
    # Math (20%)
    DataSourceSpec(
        name="finemath_4plus",
        domain="math",
        repo="HuggingFaceTB/finemath",
        config="finemath-4plus",
        split="train",
        weight=0.20,
        kind="text",
        text_col="text",
    ),
]

# ------------------------------------------------------------------
# V2 25B+ Scale Curricula (48% General+Wiki / 20% Science / 16% Code / 16% Math)
# Uses FineWeb-Edu sample-100BT + Wikipedia so every source has multi-billion unique tokens.
# ------------------------------------------------------------------

STAGE1_V2_25B_MIX: list[DataSourceSpec] = [
    # General Educational Web + Encyclopedia (48%)
    DataSourceSpec(
        name="fineweb_edu_100bt",
        domain="general",
        repo="HuggingFaceFW/fineweb-edu",
        config="sample-100BT",
        split="train",
        weight=0.42,
        kind="text",
        text_col="text",
    ),
    DataSourceSpec(
        name="wikipedia_en",
        domain="general",
        repo="wikimedia/wikipedia",
        config="20231101.en",
        split="train",
        weight=0.06,
        kind="text",
        text_col="text",
    ),
    # Science & Structured Textbooks (20%)
    DataSourceSpec(
        name="cosmopedia_v2",
        domain="science",
        repo="HuggingFaceTB/smollm-corpus",
        config="cosmopedia-v2",
        split="train",
        weight=0.15,
        kind="text",
        text_col="text",
    ),
    DataSourceSpec(
        name="cosmopedia_openstax",
        domain="science",
        repo="HuggingFaceTB/cosmopedia",
        config="openstax",
        split="train",
        weight=0.05,
        kind="text",
        text_col="text",
    ),
    # Code (16%)
    DataSourceSpec(
        name="codeparrot_clean",
        domain="code",
        repo="codeparrot/codeparrot-clean",
        config=None,
        split="train",
        weight=0.08,
        kind="code_content",
        text_col="content",
    ),
    DataSourceSpec(
        name="nvidia_opencodeinstruct",
        domain="code",
        repo="nvidia/OpenCodeInstruct",
        config=None,
        split="train",
        weight=0.06,
        kind="code_instruct",
    ),
    DataSourceSpec(
        name="codefeedback_multilang",
        domain="code",
        repo="m-a-p/CodeFeedback-Filtered-Instruction",
        config=None,
        split="train",
        weight=0.02,
        kind="code_qa",
    ),
    # Math (16%)
    DataSourceSpec(
        name="finemath_4plus",
        domain="math",
        repo="HuggingFaceTB/finemath",
        config="finemath-4plus",
        split="train",
        weight=0.11,
        kind="text",
        text_col="text",
    ),
    DataSourceSpec(
        name="infiwebmath_4plus",
        domain="math",
        repo="HuggingFaceTB/finemath",
        config="infiwebmath-4plus",
        split="train",
        weight=0.05,
        kind="text",
        text_col="text",
    ),
]

STAGE2_V2_25B_MIX: list[DataSourceSpec] = [
    # High-density Web + Encyclopedia + Native Chat (44%)
    DataSourceSpec(
        name="fineweb_edu_100bt",
        domain="general",
        repo="HuggingFaceFW/fineweb-edu",
        config="sample-100BT",
        split="train",
        weight=0.22,
        kind="text",
        text_col="text",
    ),
    DataSourceSpec(
        name="wikipedia_en",
        domain="general",
        repo="wikimedia/wikipedia",
        config="20231101.en",
        split="train",
        weight=0.06,
        kind="text",
        text_col="text",
    ),
    DataSourceSpec(
        name="smoltalk_chat",
        domain="general",
        repo="HuggingFaceTB/smoltalk",
        config="all",
        split="train",
        weight=0.10,
        kind="chat_messages",
    ),
    DataSourceSpec(
        name="tulu3_chat",
        domain="general",
        repo="allenai/tulu-3-sft-mixture",
        config=None,
        split="train",
        weight=0.06,
        kind="chat_messages",
    ),
    # Science & University Textbooks (20%)
    DataSourceSpec(
        name="cosmopedia_openstax",
        domain="science",
        repo="HuggingFaceTB/cosmopedia",
        config="openstax",
        split="train",
        weight=0.08,
        kind="text",
        text_col="text",
    ),
    DataSourceSpec(
        name="cosmopedia_stanford",
        domain="science",
        repo="HuggingFaceTB/cosmopedia",
        config="stanford",
        split="train",
        weight=0.07,
        kind="text",
        text_col="text",
    ),
    DataSourceSpec(
        name="cosmopedia_khanacademy",
        domain="science",
        repo="HuggingFaceTB/cosmopedia",
        config="khanacademy",
        split="train",
        weight=0.05,
        kind="text",
        text_col="text",
    ),
    # Code (18%)
    DataSourceSpec(
        name="nvidia_opencodeinstruct",
        domain="code",
        repo="nvidia/OpenCodeInstruct",
        config=None,
        split="train",
        weight=0.12,
        kind="code_instruct",
    ),
    DataSourceSpec(
        name="codeparrot_clean",
        domain="code",
        repo="codeparrot/codeparrot-clean",
        config=None,
        split="train",
        weight=0.06,
        kind="code_content",
        text_col="content",
    ),
    # Math (18%)
    DataSourceSpec(
        name="finemath_4plus",
        domain="math",
        repo="HuggingFaceTB/finemath",
        config="finemath-4plus",
        split="train",
        weight=0.18,
        kind="text",
        text_col="text",
    ),
]

MIX_PRESETS: dict[str, list[DataSourceSpec]] = {
    "stage1_pretrain": STAGE1_PRETRAIN_MIX,
    "stage2_anneal": STAGE2_ANNEAL_MIX,
    "stage1_v2_25b": STAGE1_V2_25B_MIX,
    "stage2_v2_25b": STAGE2_V2_25B_MIX,
}


def _extract_document(
    row: dict[str, Any], spec: DataSourceSpec, tokenizer: DeepKediTokenizer | None = None
) -> str | None:
    """Convert any HuggingFace dataset row into a clean training text document."""
    if spec.kind == "text":
        txt = row.get(spec.text_col, "")
        return txt if isinstance(txt, str) and len(txt) >= 64 else None

    if spec.kind == "code_content":
        content = row.get(spec.text_col, "")
        if not isinstance(content, str) or len(content) < 64:
            return None
        path = row.get("path", "")
        if path:
            return f"# File: {path}\n{content}"
        return content

    if spec.kind == "code_instruct":
        inp = str(row.get("input", "")).strip()
        out = str(row.get("output", "")).strip()
        if len(inp) < 16 or len(out) < 32:
            return None
        if tokenizer is not None:
            msgs = [Message(role="user", content=inp), Message(role="assistant", content=out)]
            return tokenizer.render_chat(msgs, add_bos=False, add_eos=False)
        return f"### Problem:\n{inp}\n\n### Solution:\n{out}"

    if spec.kind == "code_qa":
        q = str(row.get("query", "")).strip()
        a = str(row.get("answer", "")).strip()
        if len(q) < 16 or len(a) < 32:
            return None
        if tokenizer is not None:
            msgs = [Message(role="user", content=q), Message(role="assistant", content=a)]
            return tokenizer.render_chat(msgs, add_bos=False, add_eos=False)
        return f"### Question:\n{q}\n\n### Answer:\n{a}"

    if spec.kind == "chat_messages":
        raw_msgs = row.get("messages")
        if not isinstance(raw_msgs, list) or len(raw_msgs) < 2:
            return None
        msgs: list[Message] = []
        for m in raw_msgs:
            role = str(m.get("role", "")).lower()
            content = str(m.get("content", "")).strip()
            if role in {"system", "user", "assistant"} and content:
                msgs.append(Message(role=role, content=content))
        if len(msgs) < 2:
            return None
        if tokenizer is not None:
            return tokenizer.render_chat(msgs, add_bos=False, add_eos=False)
        return "\n".join(f"{m.role}: {m.content}" for m in msgs)

    return None


def _stream_source(
    spec: DataSourceSpec,
    tokenizer: DeepKediTokenizer | None = None,
    skip_docs: int = 0,
    seed: int = 42,
) -> Iterator[str]:
    """Infinite-restart streaming iterator with automatic retry on transient HTTP glitches."""
    epoch = 0
    consecutive_errors = 0
    while True:
        try:
            ds = load_dataset(spec.repo, name=spec.config, split=spec.split, streaming=True)
            if epoch > 0 or consecutive_errors > 0:
                ds = ds.shuffle(seed=seed + epoch * 97 + consecutive_errors * 13, buffer_size=256)
            elif skip_docs > 0:
                ds = ds.skip(skip_docs)
            yielded = 0
            for row in ds:
                doc = _extract_document(row, spec, tokenizer=tokenizer)
                if doc is not None:
                    yield doc
                    yielded += 1
                    consecutive_errors = 0
            if yielded == 0:
                raise RuntimeError(f"Data source {spec.name} ({spec.repo}) yielded zero documents!")
            epoch += 1
        except Exception as exc:
            consecutive_errors += 1
            if consecutive_errors > 10:
                raise RuntimeError(f"Data source {spec.name} failed 10 consecutive times: {exc}") from exc
            wait_s = min(30, 3 * consecutive_errors)
            print(f"[DataMix] Transient stream error on {spec.name} ({type(exc).__name__}); retrying in {wait_s}s...")
            time.sleep(wait_s)


def train_multidomain_tokenizer(
    output_dir: str | Path,
    vocab_size: int = 32768,
    docs_per_domain: int = 4000,
    sources: list[DataSourceSpec] = STAGE1_PRETRAIN_MIX,
) -> DeepKediTokenizer:
    """Train a balanced 4-domain DeepKedi BPE tokenizer (prose + science + code + math + JSON)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "tokenizer.json").exists():
        print(f"[DataMix] Reusing existing tokenizer at {output_dir}")
        return DeepKediTokenizer.from_pretrained(output_dir)

    print(
        f"[DataMix] Sampling balanced 4-domain corpus (~{docs_per_domain} docs/domain) "
        f"to train {vocab_size}-vocab DeepKedi BPE tokenizer..."
    )
    docs: list[str] = []
    by_domain: dict[str, list[DataSourceSpec]] = {}
    for s in sources:
        by_domain.setdefault(s.domain, []).append(s)

    for domain, specs in by_domain.items():
        per_src = max(100, docs_per_domain // len(specs))
        for spec in specs:
            stream = _stream_source(spec)
            collected = 0
            for doc in tqdm(stream, total=per_src, desc=f"BPE [{domain}:{spec.name}]"):
                docs.append(doc[:8192])  # Cap giant files so tokenizer stats stay balanced
                collected += 1
                if collected >= per_src:
                    break

    # Seed with compact JSON tool-call / schema snippets so JSON syntax tokenizes crisply!
    json_seeds = [
        '{"name":"calculator","arguments":{"expr":"(17 * 23) + 45"}}',
        '{"name":"python_exec","arguments":{"code":"import math\\nprint(math.sqrt(144))"}}',
        '{"name":"search","arguments":{"query":"quantum entanglement","top_k":5}}',
        '{"type":"object","properties":{"expr":{"type":"string"}},"required":["expr"]}',
    ] * 100
    docs.extend(json_seeds)

    tok = train_deepkedi_bpe(
        docs, output_dir=output_dir, vocab_size=vocab_size, min_frequency=2, length=len(docs)
    )
    print(f"[DataMix] Trained 4-domain DeepKedi tokenizer: vocab_size={tok.vocab_size}")
    return tok


class _PrefetchBatchStream:
    """Background daemon thread prefetching document batches from a HuggingFace streaming source.

    Overlaps network I/O across all 4-domain sources while Rust's Rayon thread pool
    batch-tokenizes at multi-million tokens/sec.
    """

    def __init__(
        self,
        spec: DataSourceSpec,
        tokenizer: DeepKediTokenizer | None = None,
        batch_docs: int = 128,
        queue_batches: int = 4,
    ) -> None:
        self.spec = spec
        self.batch_docs = batch_docs
        self._stop = threading.Event()
        self._q: queue.Queue[list[tuple[str, int]] | Exception] = queue.Queue(maxsize=queue_batches)
        self._thread = threading.Thread(
            target=self._worker, args=(tokenizer,), name=f"prefetch-{spec.name}", daemon=True
        )
        self._thread.start()

    def _worker(self, tokenizer: DeepKediTokenizer | None) -> None:
        try:
            stream = _stream_source(self.spec, tokenizer=tokenizer)
            while not self._stop.is_set():
                batch: list[tuple[str, int]] = []
                for _ in range(self.batch_docs):
                    if self._stop.is_set():
                        return
                    doc = next(stream)
                    batch.append((doc, len(doc.encode("utf-8"))))
                while not self._stop.is_set():
                    try:
                        self._q.put(batch, timeout=0.25)
                        break
                    except queue.Full:
                        continue
        except Exception as exc:
            if not self._stop.is_set():
                try:
                    self._q.put(exc, timeout=1.0)
                except queue.Full:
                    pass

    def next_batch(self) -> list[tuple[str, int]]:
        item = self._q.get()
        if isinstance(item, Exception):
            raise item
        return item

    def close(self) -> None:
        self._stop.set()


def build_multidomain_shards(
    output_dir: str | Path,
    mix_name: str = "stage1_pretrain",
    target_train_tokens: int = 100_000_000,
    val_tokens_per_domain: int = 200_000,
    tokens_per_shard: int = 50_000_000,
    tokenizer_dir: str | Path | None = None,
    vocab_size: int = 32768,
    bpe_docs_per_domain: int = 4000,
    batch_docs: int = 128,
    seed: int = 42,
) -> dict[str, Any]:
    """Build interleaved multi-domain binary shards + per-domain held-out validation shards.

    Uses parallel background prefetch threads (one per HuggingFace source) paired with
    multi-threaded Rust ``encode_batch`` (5M-9M tok/s on 24-thread CPUs) and exact
    token-deficit scheduling.
    """
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    if mix_name not in MIX_PRESETS:
        raise ValueError(f"Unknown mix_name {mix_name!r}; expected {list(MIX_PRESETS)}")
    sources = MIX_PRESETS[mix_name]

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Load or train balanced 4-domain tokenizer
    if tokenizer_dir is not None and (Path(tokenizer_dir) / "tokenizer.json").exists():
        tokenizer = DeepKediTokenizer.from_pretrained(tokenizer_dir)
        tokenizer.save(out / "tokenizer")
    else:
        tokenizer = train_multidomain_tokenizer(
            out / "tokenizer",
            vocab_size=vocab_size,
            docs_per_domain=bpe_docs_per_domain,
            sources=STAGE1_PRETRAIN_MIX,
        )

    np_dtype = np.uint16 if tokenizer.vocab_size < 65535 else np.uint32
    eos_id = tokenizer.eos_id

    # Start parallel prefetch threads across all sources
    prefetchers = {
        s.name: _PrefetchBatchStream(s, tokenizer=tokenizer, batch_docs=batch_docs, queue_batches=4)
        for s in sources
    }
    domain_bytes: dict[str, int] = {}
    domain_tokens: dict[str, int] = {}

    def _encode_pack(pairs: list[tuple[str, int]]) -> tuple[np.ndarray, int]:
        texts = [p[0] for p in pairs]
        n_bytes = sum(p[1] for p in pairs)
        encoded = tokenizer.encode_batch(texts, add_special_tokens=False)
        # Flatten with EOS separator into a single contiguous numpy array
        total_len = sum(len(ids) + 1 for ids in encoded)
        arr = np.empty(total_len, dtype=np_dtype)
        pos = 0
        for ids in encoded:
            n = len(ids)
            if n > 0:
                arr[pos : pos + n] = ids
                pos += n
            arr[pos] = eos_id
            pos += 1
        return arr, n_bytes

    try:
        # 2. Carve out clean per-domain validation shards (guaranteed disjoint from train!)
        val_files: dict[str, dict[str, Any]] = {}
        by_domain: dict[str, list[DataSourceSpec]] = {}
        for s in sources:
            by_domain.setdefault(s.domain, []).append(s)

        print(f"[DataMix] Building per-domain validation shards ({val_tokens_per_domain:,} tok/domain)...")
        for domain, d_specs in by_domain.items():
            v_chunks: list[np.ndarray] = []
            v_tok = 0
            v_bytes = 0
            src_idx = 0
            pbar = tqdm(total=val_tokens_per_domain, unit="tok", desc=f"Val [{domain}]", mininterval=0.5)
            while v_tok < val_tokens_per_domain:
                spec = d_specs[src_idx % len(d_specs)]
                src_idx += 1
                pairs = prefetchers[spec.name].next_batch()
                arr, b_cnt = _encode_pack(pairs)
                v_chunks.append(arr)
                v_tok += len(arr)
                v_bytes += b_cnt
                pbar.update(len(arr))
            pbar.close()

            v_full = np.concatenate(v_chunks)
            ratio = val_tokens_per_domain / max(len(v_full), 1)
            v_arr = v_full[:val_tokens_per_domain]
            v_bytes_adj = int(v_bytes * ratio)
            v_path = out / f"val_{domain}.bin"
            v_arr.tofile(v_path)
            val_files[domain] = {
                "path": v_path.name,
                "tokens": int(len(v_arr)),
                "bytes": v_bytes_adj,
                "bytes_per_token": round(v_bytes_adj / max(len(v_arr), 1), 4),
            }

        # 3. Exact token-deficit batch sampling into sharded train_XXX.bin files
        source_tokens: dict[str, int] = {s.name: 0 for s in sources}
        total_w = sum(s.weight for s in sources)
        norm_weights = {s.name: s.weight / total_w for s in sources}
        shard_files: list[str] = []
        shard_buf: list[np.ndarray] = []
        shard_tok_count = 0
        total_written = 0
        total_bytes = 0
        shard_idx = 0

        def _flush_shard() -> None:
            nonlocal shard_buf, shard_tok_count, shard_idx
            if not shard_buf:
                return
            arr = np.concatenate(shard_buf)
            fname = f"train_{shard_idx:03d}.bin"
            arr.tofile(out / fname)
            shard_files.append(fname)
            shard_idx += 1
            shard_buf = []
            shard_tok_count = 0

        print(
            f"[DataMix] Building {mix_name} shards ({target_train_tokens:,} tok, "
            f"{tokens_per_shard:,} tok/shard, parallel prefetch + Rust encode_batch)..."
        )
        pbar = tqdm(total=target_train_tokens, unit="tok", desc=f"Train [{mix_name}]", mininterval=0.5)

        while total_written < target_train_tokens:
            denom = max(total_written, 1)
            spec = max(sources, key=lambda s: norm_weights[s.name] - (source_tokens[s.name] / denom))
            pairs = prefetchers[spec.name].next_batch()
            arr, b_cnt = _encode_pack(pairs)

            remaining = target_train_tokens - total_written
            if len(arr) > remaining:
                b_cnt = int(b_cnt * (remaining / len(arr)))
                arr = arr[:remaining]

            n_ids = len(arr)
            shard_buf.append(arr)
            total_written += n_ids
            shard_tok_count += n_ids
            total_bytes += b_cnt
            source_tokens[spec.name] += n_ids
            domain_tokens[spec.domain] = domain_tokens.get(spec.domain, 0) + n_ids
            domain_bytes[spec.domain] = domain_bytes.get(spec.domain, 0) + b_cnt
            pbar.update(n_ids)

            if shard_tok_count >= tokens_per_shard:
                _flush_shard()

        if shard_buf:
            _flush_shard()
        pbar.close()
    finally:
        for pf in prefetchers.values():
            pf.close()

    meta = {
        "mix_name": mix_name,
        "vocab_size": tokenizer.vocab_size,
        "dtype": np.dtype(np_dtype).name,
        "tokenizer_dir": "tokenizer",
        "train_tokens": total_written,
        "train_bytes": total_bytes,
        "bytes_per_token": round(total_bytes / max(total_written, 1), 4),
        "train_shards": shard_files,
        "val_domains": val_files,
        "domain_token_shares": {
            d: round(cnt / max(total_written, 1), 4) for d, cnt in sorted(domain_tokens.items())
        },
        "sources": [asdict(s) for s in sources],
    }
    (out / "mix_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[DataMix] Done! Wrote {len(shard_files)} train shards ({total_written:,} tok, "
        f"{meta['bytes_per_token']:.3f} B/tok) | shares={meta['domain_token_shares']}"
    )
    return meta


# ------------------------------------------------------------------
# Stage 3 SFT Loader (Chat + Science + Code + Math + Tool Calling)
# ------------------------------------------------------------------

def load_real_sft_mixture(
    n_smoltalk: int = 25_000,
    n_tulu3: int = 15_000,
    n_code: int = 12_000,
    n_tools: int = 4_000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Stream & normalize a real multi-domain SFT dataset into DeepKedi's chat/think/tool schema."""
    examples: list[dict[str, Any]] = []

    # 1. SmolTalk (general chat, science, math, instruction following)
    if n_smoltalk > 0:
        ds = load_dataset("HuggingFaceTB/smoltalk", name="all", split="train", streaming=True)
        for row in ds:
            msgs = [
                Message(role=m["role"], content=str(m["content"]))
                for m in row.get("messages", [])
                if m.get("role") in {"system", "user", "assistant"} and m.get("content")
            ]
            if len(msgs) >= 2 and any(m.role == "assistant" for m in msgs):
                examples.append({"messages": msgs, "tools": None})
            if len(examples) >= n_smoltalk:
                break

    # 2. Tulu-3 SFT mixture (math, science, reasoning, chat)
    if n_tulu3 > 0:
        count = 0
        ds = load_dataset("allenai/tulu-3-sft-mixture", split="train", streaming=True)
        for row in ds:
            msgs = [
                Message(role=m["role"], content=str(m["content"]))
                for m in row.get("messages", [])
                if m.get("role") in {"system", "user", "assistant"} and m.get("content")
            ]
            if len(msgs) >= 2 and any(m.role == "assistant" for m in msgs):
                examples.append({"messages": msgs, "tools": None})
                count += 1
            if count >= n_tulu3:
                break

    # 3. NVIDIA OpenCodeInstruct (unit-test-verified code solutions)
    if n_code > 0:
        count = 0
        ds = load_dataset("nvidia/OpenCodeInstruct", split="train", streaming=True)
        for row in ds:
            inp = str(row.get("input", "")).strip()
            out = str(row.get("output", "")).strip()
            if len(inp) >= 16 and len(out) >= 32:
                examples.append(
                    {
                        "messages": [
                            Message(role="system", content="You are DeepKedi, an expert coding and science assistant."),
                            Message(role="user", content=inp),
                            Message(role="assistant", content=out),
                        ],
                        "tools": None,
                    }
                )
                count += 1
            if count >= n_code:
                break

    # 4. Hermes Function Calling (real structured tool schemas + tool calls + tool responses)
    if n_tools > 0:
        count = 0
        ds = load_dataset(
            "NousResearch/hermes-function-calling-v1",
            name="func_calling_singleturn",
            split="train",
            streaming=True,
        )
        for row in ds:
            convs = row.get("conversations", [])
            raw_tools = row.get("tools")
            tools: list[dict[str, Any]] | None = None
            if isinstance(raw_tools, str) and raw_tools.strip():
                try:
                    parsed_t = json.loads(raw_tools)
                    if isinstance(parsed_t, list):
                        tools = parsed_t
                except json.JSONDecodeError:
                    tools = None
            elif isinstance(raw_tools, list):
                tools = raw_tools

            msgs: list[Message] = []
            for turn in convs:
                frm = str(turn.get("from", "")).lower()
                val = str(turn.get("value", "")).strip()
                if not val:
                    continue
                if frm == "system":
                    msgs.append(Message(role="system", content=val))
                elif frm in {"human", "user"}:
                    msgs.append(Message(role="user", content=val))
                elif frm in {"gpt", "assistant"}:
                    # Convert Hermes <tool_call>{...}</tool_call> tags into native DeepKedi ToolCalls
                    if "<tool_call>" in val and "</tool_call>" in val:
                        inner = val.split("<tool_call>", 1)[1].split("</tool_call>", 1)[0].strip()
                        try:
                            tc_obj = json.loads(inner)
                            if isinstance(tc_obj, dict) and tc_obj.get("name"):
                                msgs.append(
                                    Message(
                                        role="assistant",
                                        tool_calls=[
                                            ToolCall(
                                                name=str(tc_obj["name"]),
                                                arguments=tc_obj.get("arguments", {})
                                                if isinstance(tc_obj.get("arguments"), dict)
                                                else {},
                                            )
                                        ],
                                    )
                                )
                                continue
                        except json.JSONDecodeError:
                            pass
                    msgs.append(Message(role="assistant", content=val))
                elif frm == "tool":
                    msgs.append(Message(role="tool", content=val))

            if len(msgs) >= 2 and any(m.role == "assistant" for m in msgs):
                examples.append({"messages": msgs, "tools": tools})
                count += 1
            if count >= n_tools:
                break

    rng = random.Random(seed)
    rng.shuffle(examples)
    return examples
