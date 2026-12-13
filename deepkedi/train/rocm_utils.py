"""AMD ROCm / RDNA 3.5 runtime utilities, precision helpers, and checkpoint I/O."""

from __future__ import annotations

from contextlib import nullcontext
import gc
import os
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

from deepkedi.config import ModelConfig
from deepkedi.models import DeepKediForCausalLM


def configure_rocm_env(enable_experimental_sdpa: bool = True) -> None:
    """Apply clean environment flags for AMD ROCm PyTorch performance & stability."""
    if enable_experimental_sdpa:
        os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
    # Enable high-precision float32 matmul when available
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    if dtype_name == "bf16" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if dtype_name == "fp16":
        return torch.float16
    return torch.float32


def get_autocast_ctx(dtype_name: str, device: torch.device):
    dt = resolve_dtype(dtype_name, device)
    if device.type == "cuda" and dt in {torch.bfloat16, torch.float16}:
        return torch.amp.autocast(device_type="cuda", dtype=dt)
    return nullcontext()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clear_gpu_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def peak_vram_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)


def save_checkpoint(
    model: DeepKediForCausalLM,
    save_dir: str | Path,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Save DeepKedi model weights (safetensors) + config.json cleanly."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    model.cfg.save(save_dir / "config.json")

    # Clone tied tensors cleanly for safetensors compatibility
    state = {}
    seen_ptrs: set[int] = set()
    for k, v in model.state_dict().items():
        if k == "lm_head.weight" and model.cfg.tie_word_embeddings:
            continue
        t = v.detach().cpu().contiguous()
        if t.data_ptr() in seen_ptrs:
            t = t.clone()
        seen_ptrs.add(t.data_ptr())
        state[k] = t

    save_safetensors(state, str(save_dir / "model.safetensors"))
    if extra_meta:
        import json

        (save_dir / "meta.json").write_text(json.dumps(extra_meta, indent=2), encoding="utf-8")
    return save_dir


def load_checkpoint(
    ckpt_dir: str | Path, device: torch.device | str = "cpu"
) -> DeepKediForCausalLM:
    """Load DeepKedi model from ``config.json`` + ``model.safetensors``."""
    ckpt_dir = Path(ckpt_dir)
    cfg = ModelConfig.load(ckpt_dir / "config.json")
    model = DeepKediForCausalLM(cfg)
    state = load_safetensors(str(ckpt_dir / "model.safetensors"))
    if cfg.tie_word_embeddings and "lm_head.weight" not in state:
        state["lm_head.weight"] = state["embed_tokens.weight"]
    model.load_state_dict(state, strict=True)
    return model.to(device)
