"""Flagship DeepKedi-v1 model presets & RunPod $20 budget/compute sizing calculator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from deepkedi.config import AttentionConfig, LoopConfig, MoEConfig, ModelConfig
from deepkedi.models.transformer import DeepKediForCausalLM


@dataclass(frozen=True)
class RunPodGPU:
    name: str
    vram_gb: int
    community_usd_per_hr: float
    secure_usd_per_hr: float
    achieved_bf16_tflops: float  # Conservative realistic MFU (~42-48% with torch.compile + Flash SDPA)


RUNPOD_GPUS: dict[str, RunPodGPU] = {
    "H100_SXM": RunPodGPU("H100 SXM (80GB)", 80, 2.69, 4.39, 440.0),
    "H100_PCIE": RunPodGPU("H100 PCIe (80GB)", 80, 1.99, 2.89, 320.0),
    "B200": RunPodGPU("B200 (180GB)", 180, 5.98, 8.99, 900.0),
    "RTX_5090": RunPodGPU("RTX 5090 (32GB)", 32, 0.69, 1.39, 130.0),
    "A100_SXM": RunPodGPU("A100 SXM (80GB)", 80, 1.39, 2.19, 145.0),
    "RTX_4090": RunPodGPU("RTX 4090 (24GB)", 24, 0.34, 0.89, 85.0),
}


def build_flagship_config(
    preset: str = "deepkedi-216m-a98m-mla-moe",
    vocab_size: int = 32768,
    max_seq_len: int | None = None,
) -> ModelConfig:
    """Build a RunPod $20 flagship DeepKedi-v1 ModelConfig.

    Available presets:
      - ``deepkedi-216m-a98m-mla-moe`` (Recommended $20 Overtrained Sweet Spot):
        ~216M total / ~98M active, MLA + 8 routed (top-2) + 1 shared expert, trains
        on ~12.0B tokens on H100 SXM (~55x total / ~122x active, ~3.0B tok/expert!).
      - ``deepkedi-404m-a149m-mla-moe`` (Chinchilla-Optimal Largest Non-Undertrained):
        ~404M total / ~149M active, MLA + 10 routed (top-2) + 1 shared expert, trains
        on ~8.1B tokens on H100 SXM (~20x total / ~54x active).
      - ``deepkedi-1b-a215m-mla-moe`` (Ultra-Sparse 1B Knowledge Target):
        ~976M total / ~212M active, 18L MLA + 20 routed (top-2) + 1 shared expert.
      - ``deepkedi-1b-a327m-mla-moe`` (Reasoning-Optimized 1B Flagship):
        1,002.1M total / 327.3M active (293.8M active non-emb), 24L (2 dense + 22 MoE)
        MLA + 16 routed (top-3, 560 combos/layer, 18.75% tok/expert) + 1 shared expert,
        native 4,096 default context (YaRN-ready to 16K/32K).
      - ``deepkedi-1b-a240m-flash``: ~1.00B total / ~238M active, Hybrid GLA/GQA (4.5x
        smaller KV cache) + 20 routed top-2 + 1 shared expert.
      - ``deepkedi-1b-a210m-gqa-moe``: ~973M total / ~209M active, GQA + Fine-Grained MoE.
      - ``deepkedi-500m-loop-mla-moe``: ~471M unique params looped 4x (20 eff. layers),
        parameter-efficient reasoning specialist with test-time loop scaling.
      - ``deepkedi-300m-dense``: ~282M Chinchilla-optimal dense baseline.
    """
    seq_len = int(max_seq_len) if max_seq_len is not None else (
        4096 if preset == "deepkedi-1b-a327m-mla-moe" else 2048
    )

    if preset == "deepkedi-216m-a98m-mla-moe":
        return ModelConfig(
            name=preset,
            arch_family="mla_moe",
            vocab_size=vocab_size,
            d_model=640,
            n_layers=16,
            intermediate_size=1920,
            max_seq_len=seq_len,
            tie_word_embeddings=True,
            ffn_type="moe",
            attention=AttentionConfig(
                attn_type="mla",
                n_heads=10,
                n_kv_heads=10,
                head_dim=64,
                kv_lora_rank=160,
                q_lora_rank=0,
                rope_head_dim=32,
                v_head_dim=64,
                rope_theta=100000.0,
            ),
            moe=MoEConfig(
                num_routed_experts=8,
                num_shared_experts=1,
                top_k=2,
                first_k_dense_replace=2,
                expert_intermediate_size=640,
                shared_intermediate_size=640,
                use_aux_free_balancing=True,
                bias_update_speed=1e-3,
                router_z_loss_coef=1e-3,
                aux_load_balance_coef=1e-4,
                step_conditioned_routing=True,
            ),
        )

    if preset == "deepkedi-404m-a149m-mla-moe":
        return ModelConfig(
            name=preset,
            arch_family="mla_moe",
            vocab_size=vocab_size,
            d_model=768,
            n_layers=18,
            intermediate_size=2304,
            max_seq_len=seq_len,
            tie_word_embeddings=True,
            ffn_type="moe",
            attention=AttentionConfig(
                attn_type="mla",
                n_heads=12,
                n_kv_heads=12,
                head_dim=64,
                kv_lora_rank=192,
                q_lora_rank=0,
                rope_head_dim=32,
                v_head_dim=64,
                rope_theta=100000.0,
            ),
            moe=MoEConfig(
                num_routed_experts=10,
                num_shared_experts=1,
                top_k=2,
                first_k_dense_replace=2,
                expert_intermediate_size=768,
                shared_intermediate_size=768,
                use_aux_free_balancing=True,
                bias_update_speed=1e-3,
                router_z_loss_coef=1e-3,
                aux_load_balance_coef=1e-4,
                step_conditioned_routing=True,
            ),
        )

    moe_20 = MoEConfig(
        num_routed_experts=20,
        num_shared_experts=1,
        top_k=2,
        first_k_dense_replace=2,
        expert_intermediate_size=768,
        shared_intermediate_size=768,
        use_aux_free_balancing=True,
        bias_update_speed=1e-3,
        router_z_loss_coef=1e-3,
        aux_load_balance_coef=1e-4,
        step_conditioned_routing=True,
    )

    if preset == "deepkedi-1b-a215m-mla-moe":
        return ModelConfig(
            name=preset,
            arch_family="mla_moe",
            vocab_size=vocab_size,
            d_model=1024,
            n_layers=18,
            intermediate_size=2816,
            max_seq_len=seq_len,
            tie_word_embeddings=True,
            ffn_type="moe",
            attention=AttentionConfig(
                attn_type="mla",
                n_heads=16,
                n_kv_heads=16,
                head_dim=64,
                kv_lora_rank=256,
                q_lora_rank=0,
                rope_head_dim=32,
                v_head_dim=64,
                rope_theta=100000.0,
            ),
            moe=moe_20,
        )

    if preset == "deepkedi-1b-a327m-mla-moe":
        return ModelConfig(
            name=preset,
            arch_family="mla_moe",
            vocab_size=vocab_size,
            d_model=1024,
            n_layers=24,
            intermediate_size=3072,
            max_seq_len=seq_len,
            tie_word_embeddings=True,
            ffn_type="moe",
            attention=AttentionConfig(
                attn_type="mla",
                n_heads=16,
                n_kv_heads=16,
                head_dim=64,
                kv_lora_rank=256,
                q_lora_rank=0,
                rope_head_dim=32,
                v_head_dim=64,
                rope_theta=100000.0,
            ),
            moe=MoEConfig(
                num_routed_experts=16,
                num_shared_experts=1,
                top_k=3,
                first_k_dense_replace=2,
                expert_intermediate_size=768,
                shared_intermediate_size=768,
                use_aux_free_balancing=True,
                bias_update_speed=1e-3,
                router_z_loss_coef=1e-3,
                aux_load_balance_coef=1e-4,
                step_conditioned_routing=True,
            ),
        )

    if preset == "deepkedi-1b-a240m-flash":
        return ModelConfig(
            name=preset,
            arch_family="hybrid_gla_moe",
            vocab_size=vocab_size,
            d_model=1024,
            n_layers=18,
            intermediate_size=2816,
            max_seq_len=seq_len,
            tie_word_embeddings=True,
            ffn_type="moe",
            attention=AttentionConfig(
                attn_type="hybrid_gla_gqa",
                n_heads=16,
                n_kv_heads=4,
                head_dim=64,
                qk_norm=True,
                full_attn_every=4,
                gla_chunk_size=64,
                rope_theta=100000.0,
            ),
            moe=moe_20,
        )

    if preset == "deepkedi-1b-a210m-gqa-moe":
        return ModelConfig(
            name=preset,
            arch_family="moe",
            vocab_size=vocab_size,
            d_model=1024,
            n_layers=18,
            intermediate_size=2816,
            max_seq_len=seq_len,
            tie_word_embeddings=True,
            ffn_type="moe",
            attention=AttentionConfig(
                attn_type="gqa",
                n_heads=16,
                n_kv_heads=4,
                head_dim=64,
                qk_norm=True,
                rope_theta=100000.0,
            ),
            moe=moe_20,
        )

    if preset == "deepkedi-500m-loop-mla-moe":
        return ModelConfig(
            name=preset,
            arch_family="looped_mla_moe",
            vocab_size=vocab_size,
            d_model=1024,
            n_layers=18,
            intermediate_size=2816,
            max_seq_len=seq_len,
            tie_word_embeddings=True,
            ffn_type="moe",
            attention=AttentionConfig(
                attn_type="mla",
                n_heads=16,
                n_kv_heads=16,
                head_dim=64,
                kv_lora_rank=256,
                rope_head_dim=32,
                v_head_dim=64,
                rope_theta=100000.0,
            ),
            moe=moe_20,
            loop=LoopConfig(
                enabled=True,
                prelude_layers=2,
                core_layers=4,
                coda_layers=2,
                num_loops=4,
                input_injection="gate",
                step_conditioning="ada_norm",
                deep_supervision_weight=0.0,
            ),
        )

    if preset == "deepkedi-300m-dense":
        return ModelConfig(
            name=preset,
            arch_family="dense",
            vocab_size=vocab_size,
            d_model=1024,
            n_layers=22,
            intermediate_size=2816,
            max_seq_len=seq_len,
            tie_word_embeddings=True,
            ffn_type="swiglu",
            attention=AttentionConfig(
                attn_type="gqa",
                n_heads=16,
                n_kv_heads=4,
                head_dim=64,
                qk_norm=True,
                rope_theta=100000.0,
            ),
        )

    raise ValueError(f"Unknown flagship preset: {preset!r}")


FLAGSHIP_PRESETS: list[str] = [
    "deepkedi-216m-a98m-mla-moe",
    "deepkedi-404m-a149m-mla-moe",
    "deepkedi-1b-a215m-mla-moe",
    "deepkedi-1b-a327m-mla-moe",
    "deepkedi-1b-a240m-flash",
    "deepkedi-1b-a210m-gqa-moe",
    "deepkedi-500m-loop-mla-moe",
    "deepkedi-300m-dense",
]


def estimate_runpod_plan(
    preset: str = "deepkedi-216m-a98m-mla-moe",
    gpu_key: str = "H100_SXM",
    total_budget_usd: float = 20.0,
    pretrain_budget_frac: float = 0.85,
    use_secure_cloud: bool = False,
) -> dict[str, Any]:
    """Compute exact parameter, token, FLOP, wall-clock, and cost plan for RunPod."""
    cfg = build_flagship_config(preset)
    model = DeepKediForCausalLM(cfg)
    p = model.count_parameters()
    flops_per_tok = model.estimate_flops_per_token(cfg.max_seq_len)
    kv_bytes = model.kv_cache_bytes_per_token(2)

    gpu = RUNPOD_GPUS[gpu_key]
    hourly = gpu.secure_usd_per_hr if use_secure_cloud else gpu.community_usd_per_hr
    pretrain_usd = total_budget_usd * pretrain_budget_frac
    posttrain_usd = total_budget_usd - pretrain_usd
    pretrain_hours = pretrain_usd / hourly
    posttrain_hours = posttrain_usd / hourly

    total_flops = pretrain_hours * 3600.0 * gpu.achieved_bf16_tflops * 1e12
    tokens = total_flops / flops_per_tok
    tok_per_active_param = tokens / max(p["active_total_per_token"], 1)
    tok_per_total_param = tokens / max(p["total"], 1)
    bf16_weights_gb = (p["total"] * 2.0) / 1e9
    q4_weights_gb = (p["total"] * 0.55) / 1e9

    return {
        "preset": preset,
        "gpu": gpu.name,
        "usd_per_hr": hourly,
        "total_budget_usd": total_budget_usd,
        "pretrain_usd": round(pretrain_usd, 2),
        "posttrain_usd": round(posttrain_usd, 2),
        "pretrain_hours": round(pretrain_hours, 2),
        "posttrain_hours": round(posttrain_hours, 2),
        "total_params_M": round(p["total"] / 1e6, 1),
        "active_params_M": round(p["active_total_per_token"] / 1e6, 1),
        "effective_depth": p["effective_depth"],
        "gflops_per_tok": round(flops_per_tok / 1e9, 2),
        "total_eflops": round(total_flops / 1e18, 2),
        "pretrain_tokens_B": round(tokens / 1e9, 2),
        "tokens_per_active_param": round(tok_per_active_param, 1),
        "tokens_per_total_param": round(tok_per_total_param, 1),
        "kv_bytes_per_tok": kv_bytes,
        "bf16_weights_gb": round(bf16_weights_gb, 2),
        "q4_weights_gb": round(q4_weights_gb, 2),
    }
