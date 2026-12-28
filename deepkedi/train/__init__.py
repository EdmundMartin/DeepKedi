"""Training, SFT, and GRPO RL engines for DeepKedi on AMD ROCm / CUDA / CPU."""

from deepkedi.train.embed_trainer import (
    EmbedTrainConfig,
    build_embed_optimizer,
    run_embed_training,
    warmstart_text_embeddings_from_llm,
)
from deepkedi.train.grpo import GRPOConfig, GRPOTrainer, compute_tool_math_reward
from deepkedi.train.optimizer import MuonAdamW, build_lr_schedule, build_optimizer
from deepkedi.train.pretrain import PretrainResult, eval_lm_loss, run_pretrain
from deepkedi.train.rocm_utils import clear_gpu_memory, get_autocast_ctx, get_device, seed_everything
from deepkedi.train.sft import SFTResult, run_sft

__all__ = [
    "EmbedTrainConfig",
    "GRPOConfig",
    "GRPOTrainer",
    "MuonAdamW",
    "PretrainResult",
    "SFTResult",
    "build_embed_optimizer",
    "build_lr_schedule",
    "build_optimizer",
    "clear_gpu_memory",
    "compute_tool_math_reward",
    "eval_lm_loss",
    "get_autocast_ctx",
    "get_device",
    "run_embed_training",
    "run_pretrain",
    "run_sft",
    "seed_everything",
    "warmstart_text_embeddings_from_llm",
]
