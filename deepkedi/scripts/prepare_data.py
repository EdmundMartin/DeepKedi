"""CLI: Stream FineWeb-Edu, train DeepKedi BPE tokenizer, and build memmap binary shards."""

from __future__ import annotations

import argparse
from pathlib import Path

from deepkedi.data import build_fineweb_shards


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare DeepKedi tokenizer & FineWeb-Edu binary shards.")
    parser.add_argument("--output-dir", type=str, default="data/fineweb_edu")
    parser.add_argument("--train-tokens", type=int, default=15_000_000)
    parser.add_argument("--val-tokens", type=int, default=600_000)
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--bpe-docs", type=int, default=12000)
    parser.add_argument("--tokenizer-path", type=str, default=None, help="Optional existing HF tokenizer to wrap.")
    parser.add_argument("--dataset", type=str, default="HuggingFaceFW/fineweb-edu")
    parser.add_argument("--dataset-config", type=str, default="sample-10BT")
    args = parser.parse_args()

    meta, tok = build_fineweb_shards(
        output_dir=Path(args.output_dir),
        target_train_tokens=args.train_tokens,
        target_val_tokens=args.val_tokens,
        tokenizer_path=args.tokenizer_path,
        train_bpe_vocab_size=args.vocab_size,
        bpe_train_docs=args.bpe_docs,
        dataset_name=args.dataset,
        dataset_config=args.dataset_config,
    )
    print(f"\nReady! vocab={tok.vocab_size}, train={meta.train_tokens:,}, val={meta.val_tokens:,}, bytes/tok={meta.bytes_per_token:.3f}")


if __name__ == "__main__":
    main()
