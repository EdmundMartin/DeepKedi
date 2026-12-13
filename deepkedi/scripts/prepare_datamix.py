"""CLI: Build DeepKedi's 4-domain (General/Chat, Science, Code, Math) binary shards & 32K tokenizer."""

from __future__ import annotations

import argparse
from pathlib import Path

from deepkedi.data.datamix import MIX_PRESETS, build_multidomain_shards


def main() -> None:
    parser = argparse.ArgumentParser(description="Build DeepKedi 4-domain pretraining/annealing shards.")
    parser.add_argument("--output-dir", type=str, default="data/mix_stage1")
    parser.add_argument("--mix", type=str, default="stage1_pretrain", choices=list(MIX_PRESETS))
    parser.add_argument("--train-tokens", type=int, default=4_800_000_000)
    parser.add_argument("--val-tokens-per-domain", type=int, default=250_000)
    parser.add_argument("--tokens-per-shard", type=int, default=100_000_000)
    parser.add_argument("--tokenizer-dir", type=str, default=None, help="Reuse existing tokenizer directory.")
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument("--bpe-docs-per-domain", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    meta = build_multidomain_shards(
        output_dir=Path(args.output_dir),
        mix_name=args.mix,
        target_train_tokens=args.train_tokens,
        val_tokens_per_domain=args.val_tokens_per_domain,
        tokens_per_shard=args.tokens_per_shard,
        tokenizer_dir=args.tokenizer_dir,
        vocab_size=args.vocab_size,
        bpe_docs_per_domain=args.bpe_docs_per_domain,
        seed=args.seed,
    )
    print(f"\nBuilt {args.mix}: {meta['train_tokens']:,} train tok across {len(meta['train_shards'])} shards.")
    print(f"Domain shares: {meta['domain_token_shares']}")


if __name__ == "__main__":
    main()
