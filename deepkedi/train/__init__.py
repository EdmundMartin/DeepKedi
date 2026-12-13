"""Training, SFT, and GRPO RL engines for DeepKedi on AMD ROCm / CUDA / CPU."""

from deepkedi.train.grpo import GRPOConfig, GRPOTrainer, compute_tool_math_reward
from deepkedi.train.optimizer import MuonAdamW, build_lr_schedule, build_optimizer
from deepkedi.train.pretrain import PretrainResult, eval_lm_loss, run_pretrain
from deepkedi.train.rocm_utils import clear_gpu_memory, get_autocast_ctx, get_device, seed_everything
from deepkedi.train.sft import SFTResult, run_sft

__all__ = [
    "GRPOConfig",
    "GRPOTrainer",
    "MuonAdamW",
    "PretrainResult",
    "SFTResult",
    "build_lr_schedule",
    "build_optimizer",
    "clear_gpu_memory",
    "compute_tool_math_reward",
    "eval_lm_loss",
    "get_autocast_ctx",
    "get_device",
    "run_pretrain",
    "run_sft",
    "seed_everything",
]
