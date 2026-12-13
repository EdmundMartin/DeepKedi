"""Architecture Zoo registry & Iso-Parameter / Scaling-Ladder builders for DeepKedi.

Exposes 8 distinct research-grade architectures under controlled size tiers so
Looped vs. Non-Looped, Dense vs. MoE, GQA vs. MLA vs. Hybrid GLA, and Standard vs.
mHC residuals can be compared fairly on local AMD ROCm hardware and scaled up cleanly.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

from deepkedi.config import AttentionConfig, LoopConfig, MoEConfig, ModelConfig
from deepkedi.models.transformer import DeepKediForCausalLM


ArchName = Literal[
    "dense",
    "looped_dense",
    "moe",
    "looped_moe",
    "mla",
    "hybrid_gla",
    "looped_mla",
    "mhc_dense",
]

ALL_ARCHITECTURES: list[ArchName] = [
    "dense",
    "looped_dense",
    "moe",
    "looped_moe",
    "mla",
    "hybrid_gla",
    "looped_mla",
    "mhc_dense",
]

# Scaling ladder base dimensions (designed for local Radeon 890M 15.4 GB VRAM up to 200M+)
SCALE_SPECS: dict[str, dict[str, int]] = {
    # ~4M-7M total params (ultra-fast sweeps & scaling ladder rung 1)
    "tiny": {"d_model": 192, "n_layers": 6, "n_heads": 6, "n_kv_heads": 2, "head_dim": 32, "inter": 512},
    # ~12M-18M total params (architecture bake-off sweet spot & rung 2)
    "nano": {"d_model": 256, "n_layers": 8, "n_heads": 8, "n_kv_heads": 4, "head_dim": 32, "inter": 704},
    # ~15M-28M total params (intermediate scaling rung)
    "mini": {"d_model": 320, "n_layers": 9, "n_heads": 10, "n_kv_heads": 2, "head_dim": 32, "inter": 896},
    # ~22M-43M total params (rung 3)
    "micro": {"d_model": 384, "n_layers": 10, "n_heads": 6, "n_kv_heads": 2, "head_dim": 64, "inter": 1024},
    # ~60M-85M total params (rung 4 - strong local pretrain)
    "small": {"d_model": 512, "n_layers": 12, "n_heads": 8, "n_kv_heads": 4, "head_dim": 64, "inter": 1408},
    # ~140M-180M total params (rung 5 - local flagship on 15.4 GB Radeon 890M)
    "base": {"d_model": 768, "n_layers": 16, "n_heads": 12, "n_kv_heads": 4, "head_dim": 64, "inter": 2048},
}


def _round_mult(val: int, mult: int = 64) -> int:
    return max(mult, ((val + mult // 2) // mult) * mult)


def build_arch_config(
    arch: ArchName,
    scale: str = "nano",
    vocab_size: int = 16384,
    max_seq_len: int = 512,
    num_loops: int = 4,
    iso_param_looped: bool = True,
) -> ModelConfig:
    """Build a fair, well-proportioned ModelConfig for any architecture in the zoo.

    Args:
        arch: Architecture preset name from ``ALL_ARCHITECTURES``.
        scale: One of ``"tiny"``, ``"nano"``, ``"micro"``, ``"small"``, ``"base"``.
        vocab_size: Tokenizer vocabulary size.
        max_seq_len: Maximum context length.
        num_loops: Default recurrent core iterations for looped architectures.
        iso_param_looped: When True, looped architectures widen their hidden dim or
            core layers so their *total parameter count* closely matches the dense
            baseline at the same scale (instead of having half the params).
    """
    if scale not in SCALE_SPECS:
        raise ValueError(f"Unknown scale {scale!r}; expected one of {list(SCALE_SPECS)}")
    s = SCALE_SPECS[scale]
    d_model = s["d_model"]
    n_layers = s["n_layers"]
    n_heads = s["n_heads"]
    n_kv_heads = s["n_kv_heads"]
    head_dim = s["head_dim"]
    inter = s["inter"]

    base_attn = AttentionConfig(
        attn_type="gqa",
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        qk_norm=True,
        kv_lora_rank=max(32, d_model // 4),
        q_lora_rank=0,
        rope_head_dim=max(16, head_dim // 2),
        v_head_dim=head_dim,
        full_attn_every=4,
        gla_chunk_size=64,
    )

    # For looped models: Prelude(1) + Core(core_l) x K + Coda(1)
    # Effective depth = 1 + core_l * num_loops + 1 (e.g. 1 + 2*4 + 1 = 10 or 1 + 3*4 + 1 = 14)
    core_l = max(2, n_layers // 4)
    # If iso_param_looped=True and unique_layers < n_layers, compensate width slightly
    # so unique parameter count matches the non-looped dense baseline cleanly.
    loop_d = d_model
    loop_inter = inter
    loop_heads = n_heads
    loop_kv_heads = n_kv_heads
    loop_head_dim = head_dim
    if iso_param_looped:
        unique_l = 2 + core_l
        if unique_l < n_layers:
            # Increase intermediate & slightly widen core layers by using more core layers if needed
            # Easiest clean iso-param match: set core_l = max(2, n_layers - 2) -> NO, that removes param reuse!
            # Better: widen d_model by ~sqrt(n_layers / unique_l) rounded to head_dim multiple!
            ratio = (n_layers / unique_l) ** 0.5
            # Keep head_dim fixed, scale n_heads
            new_heads = max(n_heads, int(round(n_heads * ratio)))
            # Keep divisible by n_kv_heads
            if new_heads % n_kv_heads != 0:
                new_heads = ((new_heads + n_kv_heads - 1) // n_kv_heads) * n_kv_heads
            loop_heads = new_heads
            loop_d = loop_heads * head_dim
            loop_inter = _round_mult(int(round(inter * (loop_d / d_model))), 64)

    loop_attn = replace(
        base_attn,
        n_heads=loop_heads,
        n_kv_heads=loop_kv_heads,
        head_dim=loop_head_dim,
        kv_lora_rank=max(32, loop_d // 4),
    )

    # Fine-grained MoE config: 8 routed experts (top-2 active) + 1 shared expert
    # Each routed expert has ~1/3 of dense intermediate -> active FFN = (1 + 2)/3 = 1.0x dense FLOPs!
    moe_exp_inter = _round_mult(max(64, inter // 3), 64)
    moe_cfg = MoEConfig(
        num_routed_experts=8,
        num_shared_experts=1,
        top_k=2,
        expert_intermediate_size=moe_exp_inter,
        shared_intermediate_size=moe_exp_inter,
        use_aux_free_balancing=True,
        bias_update_speed=2e-3,
        router_z_loss_coef=1e-3,
        step_conditioned_routing=True,
    )

    loop_cfg = LoopConfig(
        enabled=True,
        prelude_layers=1,
        core_layers=core_l,
        coda_layers=1,
        num_loops=num_loops,
        input_injection="gate",
        step_conditioning="ada_norm",
        deep_supervision_weight=0.15,
    )

    if arch == "dense":
        return ModelConfig(
            name=f"deepkedi-dense-{scale}",
            arch_family="dense",
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            intermediate_size=inter,
            max_seq_len=max_seq_len,
            ffn_type="swiglu",
            attention=base_attn,
        )

    if arch == "looped_dense":
        return ModelConfig(
            name=f"deepkedi-looped-dense-{scale}",
            arch_family="looped_dense",
            vocab_size=vocab_size,
            d_model=loop_d,
            n_layers=n_layers,
            intermediate_size=loop_inter,
            max_seq_len=max_seq_len,
            ffn_type="swiglu",
            attention=loop_attn,
            loop=loop_cfg,
        )

    if arch == "moe":
        return ModelConfig(
            name=f"deepkedi-moe-{scale}",
            arch_family="moe",
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            intermediate_size=inter,
            max_seq_len=max_seq_len,
            ffn_type="moe",
            attention=base_attn,
            moe=moe_cfg,
        )

    if arch == "looped_moe":
        # Looped MoE reuses experts across loops -> keep base width so total params match MoE/Dense!
        loop_moe_cfg = replace(moe_cfg, expert_intermediate_size=_round_mult(max(64, inter // 3), 64))
        return ModelConfig(
            name=f"deepkedi-looped-moe-{scale}",
            arch_family="looped_moe",
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            intermediate_size=inter,
            max_seq_len=max_seq_len,
            ffn_type="moe",
            attention=base_attn,
            moe=loop_moe_cfg,
            loop=loop_cfg,
        )

    if arch == "mla":
        mla_attn = replace(base_attn, attn_type="mla")
        return ModelConfig(
            name=f"deepkedi-mla-{scale}",
            arch_family="mla",
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            intermediate_size=inter,
            max_seq_len=max_seq_len,
            ffn_type="swiglu",
            attention=mla_attn,
        )

    if arch == "hybrid_gla":
        gla_attn = replace(base_attn, attn_type="hybrid_gla_gqa", full_attn_every=4)
        return ModelConfig(
            name=f"deepkedi-hybrid-gla-{scale}",
            arch_family="hybrid_gla",
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            intermediate_size=inter,
            max_seq_len=max_seq_len,
            ffn_type="swiglu",
            attention=gla_attn,
        )

    if arch == "looped_mla":
        lmla_attn = replace(loop_attn, attn_type="mla")
        return ModelConfig(
            name=f"deepkedi-looped-mla-{scale}",
            arch_family="looped_mla",
            vocab_size=vocab_size,
            d_model=loop_d,
            n_layers=n_layers,
            intermediate_size=loop_inter,
            max_seq_len=max_seq_len,
            ffn_type="swiglu",
            attention=lmla_attn,
            loop=loop_cfg,
        )

    if arch == "mhc_dense":
        return ModelConfig(
            name=f"deepkedi-mhc-dense-{scale}",
            arch_family="mhc_dense",
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            intermediate_size=inter,
            max_seq_len=max_seq_len,
            ffn_type="swiglu",
            residual_type="mhc",
            mhc_streams=2,
            attention=base_attn,
        )

    raise ValueError(f"Unknown architecture: {arch!r}")


def summarize_arch_zoo(
    scale: str = "nano", vocab_size: int = 16384, seq_len: int = 512
) -> list[dict[str, float | int | str]]:
    """Build all architectures at ``scale`` on meta/CPU and tabulate params, FLOPs, and KV cache."""
    rows: list[dict[str, float | int | str]] = []
    for arch in ALL_ARCHITECTURES:
        cfg = build_arch_config(arch, scale=scale, vocab_size=vocab_size, max_seq_len=seq_len)
        model = DeepKediForCausalLM(cfg)
        p = model.count_parameters()
        flops = model.estimate_flops_per_token(seq_len)
        kv_b = model.kv_cache_bytes_per_token(bytes_per_elem=2)
        rows.append(
            {
                "arch": arch,
                "total_params_M": round(p["total"] / 1e6, 2),
                "non_emb_M": round(p["non_embedding"] / 1e6, 2),
                "active_non_emb_M": round(p["active_non_embedding_per_token"] / 1e6, 2),
                "unique_layers": cfg.unique_layers,
                "eff_depth": p["effective_depth"],
                "mflops_per_tok": round(flops / 1e6, 2),
                "kv_bytes_per_tok": kv_b,
            }
        )
    return rows
