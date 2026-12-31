"""Local ROCm/CUDA SigLIP Dual-Encoder Trainer with GradCache & Optional Distillation.

Key features engineered for 15.4 GB AMD Radeon 890M (and CUDA GPUs):
  1. **GradCache Contrastive Scaling**: Separates encoding from the contrastive loss
     backward pass so you can train with exact 256–1024 effective SigLIP batch sizes
     using only micro-batches of 16–64 images in VRAM.
  2. **Pure From-Scratch OR Teacher-Distilled**: Works 100% standalone with SigLIP +
     Matryoshka (MRL) loss, or blends optional relational + feature distillation from
     either an online frozen HuggingFace teacher or an offline precomputed teacher cache.
  3. **Optional DeepKedi LLM Text Warm-Start**: Optionally initializes the text encoder's
     token embeddings from an existing DeepKedi LLM checkpoint (direct copy or truncated
     SVD if factorized) without modifying the LLM release.
  4. **Resume & Graceful Ctrl+C Checkpointing**: Periodic saves + signal-safe interrupt
     saves so multi-hour local runs can pause and resume cleanly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from safetensors.torch import load_file as load_safetensors

from deepkedi.data.image_text import FrozenHFTeacher
from deepkedi.eval.retrieval import evaluate_dual_encoder_retrieval
from deepkedi.models.embeddings import (
    DeepKediDualEncoder,
    save_embed_checkpoint,
)
from deepkedi.train.optimizer import MuonAdamW, build_lr_schedule
from deepkedi.train.rocm_utils import (
    get_autocast_ctx,
    peak_vram_mb,
    seed_everything,
)


@dataclass
class EmbedTrainConfig:
    """Hyperparameters for local SigLIP dual-encoder training."""

    run_name: str = "deepkedi-embed"
    output_dir: str = "checkpoints/deepkedi_embed"
    seed: int = 42

    # Batching & GradCache
    micro_batch_size: int = 32
    effective_batch_size: int = 128
    use_grad_cache: bool = True
    epochs: int = 5
    max_steps: int | None = None  # If set, stops after max_steps optimizer updates

    # Optimizer & LR schedule
    optimizer: Literal["adamw", "muon_adamw"] = "adamw"
    learning_rate: float = 5e-4
    muon_lr: float = 1.0e-2
    logit_lr_mult: float = 10.0  # Faster calibration for scalar logit_scale & logit_bias
    auto_init_logit_bias: bool = True  # Set init logit_bias = -log(eff_bs - 1) for small local batches
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.05
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    warmup_frac: float = 0.08
    warmup_steps: int | None = None
    lr_schedule: Literal["cosine", "wsd"] = "cosine"
    wsd_decay_frac: float = 0.2

    # Optional Teacher Distillation
    distill_weight: float = 0.0  # > 0 enables distillation when teacher embeddings are available
    distill_temp: float = 0.02
    distill_rel_weight: float = 1.0
    distill_feat_weight: float = 2.0
    align_teacher_proj: bool = False  # Closed-form Procrustes SVD init of teacher_proj on --init-from continuation

    # Precision & memory
    dtype: Literal["bf16", "fp16", "fp32"] = "bf16"
    grad_checkpointing: bool = False

    # Logging, eval, checkpointing
    log_interval: int = 10
    eval_interval: int = 100
    eval_max_samples: int | None = 500
    save_interval: int = 200
    resume: bool = False

    @property
    def grad_accum_steps(self) -> int:
        return max(1, self.effective_batch_size // max(1, self.micro_batch_size))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_embed_optimizer(
    model: DeepKediDualEncoder,
    cfg: EmbedTrainConfig,
    extra_modules: list[nn.Module] | None = None,
) -> torch.optim.Optimizer:
    """Partition dual-encoder parameters cleanly for AdamW or Muon+AdamW."""
    seen: set[int] = set()
    muon_params: list[nn.Parameter] = []
    decay_params: list[nn.Parameter] = []
    nodecay_params: list[nn.Parameter] = []
    logit_params: list[nn.Parameter] = []

    named_iter: list[tuple[str, nn.Parameter]] = list(model.named_parameters())
    if extra_modules:
        for idx, mod in enumerate(extra_modules):
            for n, p in mod.named_parameters():
                named_iter.append((f"extra_{idx}.{n}", p))

    for name, p in named_iter:
        if not p.requires_grad or p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())

        if "logit_scale" in name or "logit_bias" in name:
            logit_params.append(p)
            continue

        is_no_decay = (
            p.ndim < 2
            or "norm" in name
            or "bias" in name
            or "probe" in name
        )
        is_non_muon_matrix = (
            ("embed_tokens" in name)
            or ("embed_proj" in name)
            or ("patch_embed" in name)
            or ("head_proj" in name)
            or name.startswith("extra_")
        )
        if is_no_decay:
            nodecay_params.append(p)
        elif cfg.optimizer == "muon_adamw" and p.ndim == 2 and not is_non_muon_matrix:
            muon_params.append(p)
        else:
            decay_params.append(p)

    logit_lr = cfg.learning_rate * max(cfg.logit_lr_mult, 1.0)

    if cfg.optimizer == "muon_adamw" and muon_params:
        opt = MuonAdamW(
            muon_params=muon_params,
            adam_decay_params=decay_params,
            adam_nodecay_params=nodecay_params,
            lr=cfg.learning_rate,
            muon_lr=cfg.muon_lr,
            weight_decay=cfg.weight_decay,
            betas=(cfg.beta1, cfg.beta2),
        )
        if logit_params:
            opt.add_param_group(
                {
                    "params": logit_params,
                    "kind": "adamw",
                    "lr": logit_lr,
                    "weight_decay": 0.0,
                    "betas": (cfg.beta1, cfg.beta2),
                }
            )
        return opt

    groups: list[dict[str, Any]] = [
        {"params": decay_params, "weight_decay": cfg.weight_decay, "lr": cfg.learning_rate},
        {"params": nodecay_params, "weight_decay": 0.0, "lr": cfg.learning_rate},
    ]
    if logit_params:
        groups.append({"params": logit_params, "weight_decay": 0.0, "lr": logit_lr})
    return torch.optim.AdamW(
        groups,
        lr=cfg.learning_rate,
        betas=(cfg.beta1, cfg.beta2),
        eps=1e-8,
    )


def warmstart_text_embeddings_from_llm(
    model: DeepKediDualEncoder,
    llm_ckpt_dir: str | Path,
) -> dict[str, Any]:
    """Optionally initialize text token embeddings from a DeepKedi LLM checkpoint.

    Reads ``model.safetensors`` read-only (never touches the LLM checkpoint).
    If embedding dims match, copies directly; if the text encoder uses a narrower
    factorized ``token_embed_dim < d_llm``, projects via truncated SVD so the
    top semantic subspace is preserved.
    """
    ckpt_path = Path(llm_ckpt_dir)
    sf_path = ckpt_path / "model.safetensors" if ckpt_path.is_dir() else ckpt_path
    state = load_safetensors(str(sf_path))
    if "embed_tokens.weight" not in state:
        raise KeyError(f"'embed_tokens.weight' not found in {sf_path}")

    src = state["embed_tokens.weight"].float()  # [V_src, D_src]
    dst_weight = model.text.embed_tokens.weight
    v_dst, d_dst = dst_weight.shape
    v_copy = min(src.size(0), v_dst)
    d_src = src.size(1)

    with torch.no_grad():
        if d_src == d_dst:
            projected = src[:v_copy]
            method = "direct_copy"
        elif d_dst < d_src:
            # Truncated SVD on centered embeddings preserves top principal directions
            centered = src[:v_copy] - src[:v_copy].mean(dim=0, keepdim=True)
            _, _, vh = torch.linalg.svd(centered, full_matrices=False)
            basis = vh[:d_dst].T  # [D_src, D_dst]
            projected = centered @ basis
            # Match typical embedding std (~init_std)
            std = projected.std().clamp(min=1e-6)
            projected = projected * (model.cfg.init_std / std)
            method = f"svd_{d_src}_to_{d_dst}"
        else:
            projected = torch.zeros(v_copy, d_dst, dtype=torch.float32)
            projected[:, :d_src] = src[:v_copy]
            method = f"zero_pad_{d_src}_to_{d_dst}"

        dst_weight[:v_copy].copy_(projected.to(device=dst_weight.device, dtype=dst_weight.dtype))
        if model.text.embed_tokens.padding_idx is not None:
            pad_idx = model.text.embed_tokens.padding_idx
            if 0 <= pad_idx < v_dst:
                dst_weight[pad_idx].zero_()

    return {
        "source": str(sf_path),
        "copied_tokens": v_copy,
        "src_dim": d_src,
        "dst_dim": d_dst,
        "method": method,
    }


def align_teacher_projection_procrustes(
    model: DeepKediDualEncoder,
    teacher_proj: nn.Linear,
    train_loader: DataLoader,
    device: torch.device,
    dtype_name: str = "bf16",
    teacher: FrozenHFTeacher | None = None,
    max_batches: int = 6,
) -> dict[str, float]:
    """Closed-form Orthogonal Procrustes SVD alignment of ``teacher_proj`` before step 1.

    When continuing from a pretrained dual-encoder checkpoint (``--init-from``),
    initializing ``teacher_proj`` randomly causes the feature-cosine distillation loss
    to rotate and scramble the already-converged student weights. Solving
    ``W = U @ Vt`` from ``svd(T.T @ S)`` aligns ``teacher_proj`` to the student's
    existing embedding geometry on step 0 while keeping ``W.T @ W = I`` (exact isometry).
    """
    was_training = model.training
    model.eval()
    s_vecs: list[torch.Tensor] = []
    t_vecs: list[torch.Tensor] = []

    with torch.no_grad():
        for b_idx, batch in enumerate(train_loader):
            if b_idx >= max_batches:
                break
            if "teacher_image_embeds" in batch and "teacher_text_embeds" in batch:
                ti = batch["teacher_image_embeds"].to(device, non_blocking=True)
                tt = batch["teacher_text_embeds"].to(device, non_blocking=True)
            elif teacher is not None and "raw_rgbs" in batch:
                ti, tt = teacher.encode(batch["raw_rgbs"], batch["captions"])
                ti, tt = ti.to(device), tt.to(device)
            else:
                break

            pv = batch["pixel_values"].to(device, non_blocking=True)
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            with get_autocast_ctx(dtype_name, device):
                si = model.encode_image(pv, normalize=True)
                st = model.encode_text(ids, attention_mask=mask, normalize=True)

            s_vecs.append(F.normalize(si.float(), p=2, dim=-1).cpu())
            s_vecs.append(F.normalize(st.float(), p=2, dim=-1).cpu())
            t_vecs.append(F.normalize(ti.float(), p=2, dim=-1).cpu())
            t_vecs.append(F.normalize(tt.float(), p=2, dim=-1).cpu())

    if was_training:
        model.train()

    if not s_vecs:
        return {"n_vecs": 0.0, "cos_before": 0.0, "cos_after": 0.0}

    S = torch.cat(s_vecs, dim=0)  # [2N, d_s]
    T = torch.cat(t_vecs, dim=0)  # [2N, d_t]

    with torch.no_grad():
        w_old = teacher_proj.weight.detach().float().cpu()
        p_before = F.normalize(S @ w_old.T, p=2, dim=-1)
        cos_before = float((p_before * T).sum(dim=-1).mean().item())

        # Solve max_{W^T W = I} trace(W^T (T^T S)) via reduced SVD
        M = T.T @ S  # [d_t, d_s]
        u, _, vt = torch.linalg.svd(M, full_matrices=False)
        w_opt = u @ vt  # [d_t, d_s]
        teacher_proj.weight.copy_(w_opt.to(device=teacher_proj.weight.device, dtype=teacher_proj.weight.dtype))

        p_after = F.normalize(S @ w_opt.T, p=2, dim=-1)
        cos_after = float((p_after * T).sum(dim=-1).mean().item())

    return {
        "n_vecs": float(S.size(0)),
        "cos_before": round(cos_before, 4),
        "cos_after": round(cos_after, 4),
    }


def _build_positive_mask(captions: list[str], device: torch.device) -> torch.Tensor:
    n = len(captions)
    mask = torch.eye(n, dtype=torch.bool)
    for i in range(n):
        ci = captions[i]
        for j in range(i + 1, n):
            if ci == captions[j]:
                mask[i, j] = True
                mask[j, i] = True
    return mask.to(device)


def _capture_rng_state(device: torch.device) -> tuple[torch.Tensor, torch.Tensor | None]:
    cpu_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    return cpu_state, cuda_state


def _restore_rng_state(state: tuple[torch.Tensor, torch.Tensor | None], device: torch.device) -> None:
    cpu_state, cuda_state = state
    torch.random.set_rng_state(cpu_state)
    if cuda_state is not None and device.type == "cuda":
        torch.cuda.set_rng_state(cuda_state, device)


def _step_grad_cache(
    model: DeepKediDualEncoder,
    chunks: list[dict[str, Any]],
    device: torch.device,
    cfg: EmbedTrainConfig,
    teacher: FrozenHFTeacher | None = None,
    teacher_img_proj: nn.Module | None = None,
    teacher_txt_proj: nn.Module | None = None,
) -> tuple[float, float, float]:
    """Execute one exact large-batch contrastive step using GradCache."""
    img_cache: list[torch.Tensor] = []
    txt_cache: list[torch.Tensor] = []
    t_img_cache: list[torch.Tensor] = []
    t_txt_cache: list[torch.Tensor] = []
    all_captions: list[str] = []
    rng_states: list[tuple[torch.Tensor, torch.Tensor | None]] = []

    use_distill = cfg.distill_weight > 0.0

    # --- Pass 1: No-grad forward over all chunks to gather full contrastive batch ---
    with torch.no_grad():
        for batch in chunks:
            rng_states.append(_capture_rng_state(device))
            pv = batch["pixel_values"].to(device, non_blocking=True)
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)

            with get_autocast_ctx(cfg.dtype, device):
                ie = model.encode_image(pv, normalize=True)
                te = model.encode_text(ids, attention_mask=mask, normalize=True)

            img_cache.append(ie.detach())
            txt_cache.append(te.detach())
            all_captions.extend(batch["captions"])

            if use_distill:
                if "teacher_image_embeds" in batch and "teacher_text_embeds" in batch:
                    t_img_cache.append(batch["teacher_image_embeds"].to(device, non_blocking=True))
                    t_txt_cache.append(batch["teacher_text_embeds"].to(device, non_blocking=True))
                elif teacher is not None and "raw_rgbs" in batch:
                    ti, tt = teacher.encode(batch["raw_rgbs"], batch["captions"])
                    t_img_cache.append(ti.to(device))
                    t_txt_cache.append(tt.to(device))

    chunk_sizes = [t.size(0) for t in img_cache]
    img_leaf = torch.cat(img_cache, dim=0).detach().requires_grad_(True)
    txt_leaf = torch.cat(txt_cache, dim=0).detach().requires_grad_(True)
    pos_mask = _build_positive_mask(all_captions, device=device)

    t_img_full = torch.cat(t_img_cache, dim=0) if (use_distill and len(t_img_cache) == len(chunks)) else None
    t_txt_full = torch.cat(t_txt_cache, dim=0) if (use_distill and len(t_txt_cache) == len(chunks)) else None

    # --- Loss pass on detached embedding leaves (also populates logit_scale/bias & proj grads) ---
    total_loss, siglip_loss, distill_loss, _ = model.compute_loss_from_embeddings(
        image_embeds=img_leaf,
        text_embeds=txt_leaf,
        positive_mask=pos_mask,
        teacher_image_embeds=t_img_full,
        teacher_text_embeds=t_txt_full,
        distill_weight=cfg.distill_weight if t_img_full is not None else 0.0,
        distill_temp=cfg.distill_temp,
        distill_rel_weight=cfg.distill_rel_weight,
        distill_feat_weight=cfg.distill_feat_weight,
        teacher_img_proj=teacher_img_proj,
        teacher_txt_proj=teacher_txt_proj,
    )
    total_loss.backward()

    assert img_leaf.grad is not None and txt_leaf.grad is not None
    grad_img_chunks = img_leaf.grad.detach().split(chunk_sizes, dim=0)
    grad_txt_chunks = txt_leaf.grad.detach().split(chunk_sizes, dim=0)

    # --- Pass 2: Re-forward each micro-batch with autograd & push exact cached grads ---
    for batch, g_img, g_txt, rng_st in zip(chunks, grad_img_chunks, grad_txt_chunks, rng_states):
        _restore_rng_state(rng_st, device)
        pv = batch["pixel_values"].to(device, non_blocking=True)
        ids = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)

        with get_autocast_ctx(cfg.dtype, device):
            ie = model.encode_image(pv, normalize=True)
            te = model.encode_text(ids, attention_mask=mask, normalize=True)

        surrogate = (ie.float() * g_img.float()).sum() + (te.float() * g_txt.float()).sum()
        surrogate.backward()

    d_val = float(distill_loss.detach().item()) if distill_loss is not None else 0.0
    return float(total_loss.detach().item()), float(siglip_loss.detach().item()), d_val


def _step_standard(
    model: DeepKediDualEncoder,
    chunks: list[dict[str, Any]],
    device: torch.device,
    cfg: EmbedTrainConfig,
    teacher: FrozenHFTeacher | None = None,
    teacher_img_proj: nn.Module | None = None,
    teacher_txt_proj: nn.Module | None = None,
) -> tuple[float, float, float]:
    """Standard micro-batch forward + gradient accumulation (used when accum==1 or GradCache off)."""
    n_chunks = len(chunks)
    use_distill = cfg.distill_weight > 0.0
    tot_acc, sig_acc, dis_acc = 0.0, 0.0, 0.0

    for batch in chunks:
        pv = batch["pixel_values"].to(device, non_blocking=True)
        ids = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)
        pos_mask = batch["positive_mask"].to(device, non_blocking=True)

        t_img = None
        t_txt = None
        if use_distill:
            if "teacher_image_embeds" in batch and "teacher_text_embeds" in batch:
                t_img = batch["teacher_image_embeds"].to(device, non_blocking=True)
                t_txt = batch["teacher_text_embeds"].to(device, non_blocking=True)
            elif teacher is not None and "raw_rgbs" in batch:
                ti, tt = teacher.encode(batch["raw_rgbs"], batch["captions"])
                t_img = ti.to(device)
                t_txt = tt.to(device)

        with get_autocast_ctx(cfg.dtype, device):
            out = model(
                pixel_values=pv,
                input_ids=ids,
                attention_mask=mask,
                compute_loss=True,
                positive_mask=pos_mask,
                teacher_image_embeds=t_img,
                teacher_text_embeds=t_txt,
                distill_weight=cfg.distill_weight if t_img is not None else 0.0,
                distill_temp=cfg.distill_temp,
                distill_rel_weight=cfg.distill_rel_weight,
                distill_feat_weight=cfg.distill_feat_weight,
                teacher_img_proj=teacher_img_proj,
                teacher_txt_proj=teacher_txt_proj,
            )

        assert out.loss is not None and out.siglip_loss is not None
        (out.loss / n_chunks).backward()
        tot_acc += float(out.loss.detach().item()) / n_chunks
        sig_acc += float(out.siglip_loss.detach().item()) / n_chunks
        if out.distill_loss is not None:
            dis_acc += float(out.distill_loss.detach().item()) / n_chunks

    return tot_acc, sig_acc, dis_acc


def run_embed_training(
    model: DeepKediDualEncoder,
    train_loader: DataLoader,
    cfg: EmbedTrainConfig,
    device: torch.device,
    val_loader: DataLoader | None = None,
    teacher: FrozenHFTeacher | None = None,
    teacher_embed_dim: int | None = None,
    tokenizer_dir: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train ``DeepKediDualEncoder`` locally with SigLIP (+ MRL + optional distillation)."""
    seed_everything(cfg.seed)
    model = model.to(device)
    model.set_grad_checkpointing(cfg.grad_checkpointing)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics_embed.jsonl"

    # Optional training-only SHARED linear adapter when student & teacher dims differ.
    # Sharing one orthogonally-initialized projection across both image & text forces both
    # student towers into the exact same aligned subspace rather than arbitrary rotations!
    t_dim = teacher_embed_dim or (teacher.embed_dim if teacher is not None else None)
    teacher_proj: nn.Module | None = None
    teacher_img_proj: nn.Module | None = None
    teacher_txt_proj: nn.Module | None = None
    extra_mods: list[nn.Module] = []
    if (
        cfg.distill_weight > 0.0
        and cfg.distill_feat_weight > 0.0
        and t_dim is not None
        and t_dim != model.cfg.embed_dim
    ):
        teacher_proj = nn.Linear(model.cfg.embed_dim, t_dim, bias=False).to(device)
        nn.init.orthogonal_(teacher_proj.weight)
        teacher_img_proj = teacher_proj
        teacher_txt_proj = teacher_proj
        extra_mods = [teacher_proj]

    accum = cfg.grad_accum_steps
    eff_bs = cfg.micro_batch_size * accum
    # Calibrate initial SigLIP logit_bias to the true negative log-odds -log(B - 1)
    # (Google's -10.0 assumes B=32768; at B=128, -log(127) ~= -4.84 avoids early cone collapse!)
    if cfg.auto_init_logit_bias and not cfg.resume and eff_bs > 2:
        calibrated_bias = -math.log(float(eff_bs - 1))
        with torch.no_grad():
            model.logit_bias.fill_(calibrated_bias)
        model.cfg.init_logit_bias = calibrated_bias

    steps_per_epoch = max(1, len(train_loader) // accum)
    total_steps = cfg.max_steps if cfg.max_steps is not None else (steps_per_epoch * cfg.epochs)
    warmup = cfg.warmup_steps if cfg.warmup_steps is not None else max(1, int(total_steps * cfg.warmup_frac))

    optimizer = build_embed_optimizer(model, cfg, extra_modules=extra_mods)
    base_lrs = [g["lr"] for g in optimizer.param_groups]
    lr_mult = build_lr_schedule(
        schedule_type=cfg.lr_schedule,
        max_steps=total_steps,
        warmup_steps=warmup,
        min_lr_ratio=cfg.min_lr_ratio,
        wsd_decay_frac=cfg.wsd_decay_frac,
    )

    all_params: list[nn.Parameter] = list(model.parameters())
    for mod in extra_mods:
        all_params.extend(list(mod.parameters()))

    global_step = 0
    best_r1 = -1.0
    history: list[dict[str, Any]] = []

    # Optional resume from checkpoint_latest
    latest_dir = out_dir / "checkpoint_latest"
    state_pt = latest_dir / "training_state.pt"
    if cfg.resume and state_pt.exists() and (latest_dir / "model.safetensors").exists():
        model.load_state_dict(load_safetensors(str(latest_dir / "model.safetensors")), strict=True)
        ckpt_state = torch.load(state_pt, map_location=device, weights_only=False)
        optimizer.load_state_dict(ckpt_state["optimizer"])
        global_step = int(ckpt_state.get("global_step", 0))
        best_r1 = float(ckpt_state.get("best_r1", -1.0))
        # Advance RNG seed by global_step so DataLoader shuffle draws fresh batches on resume
        seed_everything(cfg.seed + global_step)
        if teacher_proj is not None and "teacher_proj" in ckpt_state:
            teacher_proj.load_state_dict(ckpt_state["teacher_proj"])
        elif teacher_img_proj is not None and "teacher_img_proj" in ckpt_state:
            teacher_img_proj.load_state_dict(ckpt_state["teacher_img_proj"])
        if verbose:
            print(f"[EmbedTrain] Resumed from step {global_step} (best_r1={best_r1:.4f})", flush=True)

    # When continuing from a pretrained checkpoint (--init-from), align teacher_proj via
    # closed-form Procrustes SVD on step 0 so random projection gradients never scramble
    # the already-converged student representations.
    if global_step == 0 and cfg.align_teacher_proj and isinstance(teacher_proj, nn.Linear):
        align_info = align_teacher_projection_procrustes(
            model=model,
            teacher_proj=teacher_proj,
            train_loader=train_loader,
            device=device,
            dtype_name=cfg.dtype,
            teacher=teacher,
            max_batches=6,
        )
        if verbose:
            print(
                f"[EmbedTrain] Procrustes-aligned teacher_proj on {int(align_info['n_vecs']):,} vecs: "
                f"cos {align_info['cos_before']:+.4f} -> {align_info['cos_after']:+.4f}",
                flush=True,
            )

    def _save_state(tag: str, extra: dict[str, Any] | None = None) -> Path:
        meta = {
            "global_step": global_step,
            "best_r1": best_r1,
            "train_config": cfg.to_dict(),
            **(extra or {}),
        }
        ckpt_dir = save_embed_checkpoint(model, out_dir / tag, extra_meta=meta)
        if tag == "checkpoint_latest":
            st: dict[str, Any] = {
                "optimizer": optimizer.state_dict(),
                "global_step": global_step,
                "best_r1": best_r1,
            }
            if teacher_proj is not None:
                st["teacher_proj"] = teacher_proj.state_dict()
            torch.save(st, ckpt_dir / "training_state.pt")
        return ckpt_dir

    if verbose:
        counts = model.count_parameters()
        print(
            f"[EmbedTrain] {model.cfg.name} | total={counts['total']/1e6:.2f}M "
            f"(vis={counts['vision']/1e6:.2f}M, txt={counts['text']/1e6:.2f}M) | "
            f"eff_bs={cfg.micro_batch_size * accum} (micro={cfg.micro_batch_size} x {accum}, "
            f"grad_cache={cfg.use_grad_cache and accum > 1}) | steps={total_steps} | "
            f"distill_w={cfg.distill_weight}",
            flush=True,
        )

    t0 = time.perf_counter()
    samples_seen = 0
    interrupted = False

    model.train()
    try:
        while global_step < total_steps:
            chunk_buf: list[dict[str, Any]] = []
            for batch in train_loader:
                chunk_buf.append(batch)
                if len(chunk_buf) < accum:
                    continue

                # Apply LR schedule
                mult = lr_mult(global_step)
                for g, base_lr in zip(optimizer.param_groups, base_lrs):
                    g["lr"] = base_lr * mult

                optimizer.zero_grad(set_to_none=True)
                use_gc = cfg.use_grad_cache and len(chunk_buf) > 1
                if use_gc:
                    tot_l, sig_l, dis_l = _step_grad_cache(
                        model,
                        chunk_buf,
                        device,
                        cfg,
                        teacher=teacher,
                        teacher_img_proj=teacher_img_proj,
                        teacher_txt_proj=teacher_txt_proj,
                    )
                else:
                    tot_l, sig_l, dis_l = _step_standard(
                        model,
                        chunk_buf,
                        device,
                        cfg,
                        teacher=teacher,
                        teacher_img_proj=teacher_img_proj,
                        teacher_txt_proj=teacher_txt_proj,
                    )

                if cfg.grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(all_params, cfg.grad_clip)
                optimizer.step()

                # Clamp logit_scale to prevent temperature explosion
                with torch.no_grad():
                    model.logit_scale.clamp_(min=math.log(1.0), max=model.cfg.max_logit_scale)

                step_samples = sum(c["pixel_values"].size(0) for c in chunk_buf)
                samples_seen += step_samples
                chunk_buf.clear()
                global_step += 1

                if global_step % cfg.log_interval == 0 or global_step == 1 or global_step == total_steps:
                    dt = max(time.perf_counter() - t0, 1e-6)
                    pairs_per_s = samples_seen / dt
                    temp_val = float(model.logit_scale.detach().exp().item())
                    bias_val = float(model.logit_bias.detach().item())
                    rec = {
                        "step": global_step,
                        "loss": round(tot_l, 4),
                        "siglip_loss": round(sig_l, 4),
                        "distill_loss": round(dis_l, 4),
                        "lr": round(optimizer.param_groups[0]["lr"], 7),
                        "logit_scale_exp": round(temp_val, 3),
                        "logit_bias": round(bias_val, 3),
                        "pairs_per_s": round(pairs_per_s, 1),
                        "peak_vram_mb": round(peak_vram_mb(), 1),
                    }
                    history.append(rec)
                    with metrics_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                    if verbose:
                        print(
                            f"  step {global_step:5d}/{total_steps} | loss={tot_l:.4f} "
                            f"(siglip={sig_l:.4f}, distill={dis_l:.4f}) | "
                            f"t={temp_val:.2f} b={bias_val:.2f} | "
                            f"{pairs_per_s:.1f} pairs/s | vram={peak_vram_mb():.0f}MB",
                            flush=True,
                        )

                if val_loader is not None and (global_step % cfg.eval_interval == 0 or global_step == total_steps):
                    val_metrics = evaluate_dual_encoder_retrieval(
                        model,
                        val_loader,
                        device=device,
                        dtype_name=cfg.dtype,
                        max_samples=cfg.eval_max_samples,
                        eval_mrl=True,
                    )
                    mean_r1 = float(val_metrics.get("mean_r1", 0.0))
                    with metrics_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"step": global_step, "val": val_metrics}) + "\n")
                    if verbose:
                        print(
                            f"  [Eval @ {global_step}] I2T R@1={val_metrics.get('i2t_r1', 0):.3f} "
                            f"R@5={val_metrics.get('i2t_r5', 0):.3f} | "
                            f"T2I R@1={val_metrics.get('t2i_r1', 0):.3f} "
                            f"R@5={val_metrics.get('t2i_r5', 0):.3f} | "
                            f"cos_gap={val_metrics.get('cos_gap', 0):.3f}",
                            flush=True,
                        )
                        if "by_domain" in val_metrics:
                            parts = [
                                f"{dom}: R@1={dm['mean_r1']:.3f} R@5={0.5*(dm['i2t_r5']+dm['t2i_r5']):.3f}"
                                for dom, dm in val_metrics["by_domain"].items()
                            ]
                            print(f"    domains -> {' | '.join(parts)}", flush=True)
                    if mean_r1 > best_r1:
                        best_r1 = mean_r1
                        _save_state("checkpoint_best", extra={"val_metrics": val_metrics})

                if global_step % cfg.save_interval == 0:
                    _save_state("checkpoint_latest")

                if global_step >= total_steps:
                    break
    except KeyboardInterrupt:
        interrupted = True
        if verbose:
            print(f"\n[EmbedTrain] Ctrl+C caught at step {global_step} — saving checkpoint_latest...", flush=True)
        _save_state("checkpoint_latest", extra={"interrupted": True})

    final_val: dict[str, Any] = {}
    if val_loader is not None and not interrupted:
        final_val = evaluate_dual_encoder_retrieval(
            model,
            val_loader,
            device=device,
            dtype_name=cfg.dtype,
            max_samples=cfg.eval_max_samples,
            eval_mrl=True,
        )

    final_dir = _save_state("checkpoint_final", extra={"val_metrics": final_val})
    _save_state("checkpoint_latest", extra={"val_metrics": final_val})

    summary = {
        "run_name": cfg.run_name,
        "preset": model.cfg.preset,
        "steps_completed": global_step,
        "interrupted": interrupted,
        "best_mean_r1": round(best_r1, 4),
        "final_val": final_val,
        "final_checkpoint": str(final_dir),
        "params": model.count_parameters(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_vram_mb": round(peak_vram_mb(), 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
