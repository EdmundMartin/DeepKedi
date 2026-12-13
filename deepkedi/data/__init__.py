"""Data pipelines, binary memmap shards, SFT datasets, and reasoning/tool benchmarks."""

from deepkedi.data.datamix import (
    MIX_PRESETS,
    STAGE1_PRETRAIN_MIX,
    STAGE2_ANNEAL_MIX,
    DataSourceSpec,
    build_multidomain_shards,
    load_real_sft_mixture,
    train_multidomain_tokenizer,
)
from deepkedi.data.datasets import (
    MemmapLMDataset,
    SFTConversationDataset,
    ShardedMemmapDataset,
    collate_sft_batch,
)
from deepkedi.data.shards import ShardMetadata, build_fineweb_shards, load_shard_metadata
from deepkedi.data.synthetic_tasks import (
    TOOL_DEFINITIONS,
    execute_tool,
    generate_multihop_dataset,
    generate_recall_dataset,
    generate_tool_sft_dataset,
    generate_grpo_math_tool_prompts,
)

__all__ = [
    "MemmapLMDataset",
    "SFTConversationDataset",
    "ShardMetadata",
    "TOOL_DEFINITIONS",
    "build_fineweb_shards",
    "collate_sft_batch",
    "execute_tool",
    "generate_grpo_math_tool_prompts",
    "generate_multihop_dataset",
    "generate_recall_dataset",
    "generate_tool_sft_dataset",
    "load_shard_metadata",
]
