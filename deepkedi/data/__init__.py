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
from deepkedi.data.embed_datamix import (
    EMBED_MIX_PRESETS,
    HIGHRES_100K_SOURCES,
    MILESTONE1_100K_SOURCES,
    MILESTONE2_400K_SOURCES,
    QUICK_20K_SOURCES,
    SCALE_1M_SOURCES,
    VAL_4PILLAR_SOURCES,
    EmbedSourceSpec,
    build_4pillar_embed_datamix,
    summarize_embed_mix,
)
from deepkedi.data.image_text import (
    FrozenHFTeacher,
    ImagePreprocessor,
    ImageTextCollator,
    LocalManifestImageTextDataset,
    ShardedBinaryPackReader,
    SyntheticImageTextDataset,
    precompute_teacher_cache,
    precompute_teacher_cache_memmap,
    prepare_hf_image_text_cache,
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
    "EMBED_MIX_PRESETS",
    "EmbedSourceSpec",
    "FrozenHFTeacher",
    "HIGHRES_100K_SOURCES",
    "ImagePreprocessor",
    "ImageTextCollator",
    "LocalManifestImageTextDataset",
    "MILESTONE1_100K_SOURCES",
    "MILESTONE2_400K_SOURCES",
    "MemmapLMDataset",
    "QUICK_20K_SOURCES",
    "SCALE_1M_SOURCES",
    "SFTConversationDataset",
    "ShardMetadata",
    "ShardedBinaryPackReader",
    "SyntheticImageTextDataset",
    "TOOL_DEFINITIONS",
    "VAL_4PILLAR_SOURCES",
    "build_4pillar_embed_datamix",
    "build_fineweb_shards",
    "collate_sft_batch",
    "execute_tool",
    "generate_grpo_math_tool_prompts",
    "generate_multihop_dataset",
    "generate_recall_dataset",
    "generate_tool_sft_dataset",
    "load_shard_metadata",
    "precompute_teacher_cache",
    "precompute_teacher_cache_memmap",
    "prepare_hf_image_text_cache",
    "summarize_embed_mix",
]
