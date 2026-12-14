"""Configuration dataclasses for DeepKedi models, architectures, and training."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal
import json
import yaml


AttentionType = Literal["gqa", "mla", "gla", "hybrid_gla_gqa"]
FFNType = Literal["swiglu", "moe"]
ResidualType = Literal["standard", "mhc"]
RopeScalingType = Literal["none", "linear", "ntk", "yarn"]


@dataclass
class AttentionConfig:
    """Attention mechanism configuration.

    Supports:
      - ``gqa``: Grouped-Query Attention with RoPE and optional QK-Norm.
      - ``mla``: DeepSeek-V2/V3 style Multi-Head Latent Attention (low-rank KV
        compression with decoupled RoPE keys).
      - ``gla``: Gated Linear Attention / Delta-rule style recurrent attention
        with data-dependent decay gates (chunked parallel training).
      - ``hybrid_gla_gqa``: Interleaved Gated Linear Attention layers with
        periodic full GQA layers every ``full_attn_every`` layers.
    """

    attn_type: AttentionType = "gqa"
    n_heads: int = 8
    n_kv_heads: int = 4
    head_dim: int = 64
    qk_norm: bool = True
    rope_theta: float = 10000.0
    # RoPE context-extension scaling (supports DeepSeek-V3 style YaRN, Linear PI, NTK)
    rope_scaling_type: RopeScalingType = "none"
    rope_scaling_factor: float = 1.0
    rope_original_max_seq_len: int | None = None
    yarn_beta_fast: float = 32.0
    yarn_beta_slow: float = 1.0
    yarn_mscale: float = 1.0
    yarn_mscale_all_dim: float = 1.0
    attn_dropout: float = 0.0
    # Sliding window (None = full causal)
    sliding_window: int | None = None
    # MLA-specific dimensions
    kv_lora_rank: int = 64
    q_lora_rank: int = 0  # 0 = direct Q projection (saves params at small scale)
    rope_head_dim: int = 32
    v_head_dim: int = 64
    # Hybrid GLA + GQA settings
    full_attn_every: int = 4
    gla_chunk_size: int = 64
    gla_expand_k: float = 0.75
    gla_expand_v: float = 1.0


@dataclass
class MoEConfig:
    """DeepSeek-style Fine-Grained Mixture-of-Experts configuration.

    Implements shared always-active experts + fine-grained routed experts with
    auxiliary-loss-free dynamic bias load balancing (DeepSeek-V3 style) and
    optional router z-loss for stability.
    """

    num_routed_experts: int = 8
    num_shared_experts: int = 1
    top_k: int = 2
    first_k_dense_replace: int = 0  # Leading dense SwiGLU layers before MoE (DeepSeek-V3 / LittleKedi style)
    expert_intermediate_size: int | None = None  # Auto-derived if None
    shared_intermediate_size: int | None = None
    use_aux_free_balancing: bool = True
    bias_update_speed: float = 1e-3
    router_z_loss_coef: float = 1e-3
    aux_load_balance_coef: float = 0.0  # Keep 0 when using aux-free balancing
    step_conditioned_routing: bool = True  # Adds per-loop bias in Looped MoE


@dataclass
class LoopConfig:
    """Looped / Latent-Recurrent Transformer configuration (Huginn / Ouro style).

    Execution flow when ``enabled=True``:
      1. Prelude stack (``prelude_layers``) encodes input tokens into latent space ``x_0``.
      2. Recurrent Core stack (``core_layers``) runs for ``num_loops`` iterations:
         - Optional input injection: ``h = inject(h, x_0)`` (linear gate or residual add)
         - Optional step conditioning: AdaRMSNorm or learned step embedding per iteration
         - Optional deep supervision / multi-exit loss weighting across loop steps
         - Optional truncated BPTT (``bptt_steps``) for constant memory at large ``num_loops``
      3. Coda stack (``coda_layers``) decodes final latent state to logits.

    At inference time, ``num_loops`` can be overridden dynamically (``num_loops_override``)
    to test test-time compute scaling (e.g. train at K=4, evaluate at K=2,4,6,8,12).
    """

    enabled: bool = False
    prelude_layers: int = 1
    core_layers: int = 2
    coda_layers: int = 1
    num_loops: int = 4
    # Input injection strategy: "gate" (learned residual gate), "add" (scaled add), "concat_proj", "none"
    input_injection: Literal["gate", "add", "concat_proj", "none"] = "gate"
    # Step conditioning: "ada_norm" (FiLM-like scale/shift per step), "embed" (additive), "none"
    step_conditioning: Literal["ada_norm", "embed", "none"] = "ada_norm"
    max_step_embeddings: int = 32  # Supports test-time loop extrapolation up to 32 steps
    # Training tricks for stable deep recurrence
    bptt_steps: int | None = None  # None = full BPTT across all loops
    # Randomized loop count during training for better test-time extrapolation (e.g., Poisson/uniform)
    train_loop_min: int | None = None
    train_loop_max: int | None = None
    # Deep supervision: blend auxiliary LM loss from intermediate loop steps (0.0 = final step only)
    deep_supervision_weight: float = 0.15


@dataclass
class ModelConfig:
    """Unified composable configuration for all DeepKedi model architectures."""

    name: str = "deepkedi-dense"
    arch_family: str = "dense"
    vocab_size: int = 16384
    d_model: int = 384
    n_layers: int = 8  # Used when loop.enabled=False; otherwise prelude + core + coda
    intermediate_size: int = 1024  # SwiGLU hidden dim (multiple of 64/128)
    max_seq_len: int = 1024
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    logit_softcap: float = 30.0  # Gemma-2/3 style softcap (0.0 disables)
    init_std: float = 0.02
    dropout: float = 0.0

    # Composable sub-configs
    ffn_type: FFNType = "swiglu"
    residual_type: ResidualType = "standard"
    mhc_streams: int = 2  # Number of parallel residual streams when residual_type == "mhc"
    attention: AttentionConfig = field(default_factory=AttentionConfig)
    moe: MoEConfig = field(default_factory=MoEConfig)
    loop: LoopConfig = field(default_factory=LoopConfig)

    # Special token IDs (populated from DeepKediTokenizer)
    bos_token_id: int = 1
    eos_token_id: int = 2
    pad_token_id: int = 0

    @property
    def effective_depth(self) -> int:
        """Total sequential transformer block executions per forward pass."""
        if not self.loop.enabled:
            return self.n_layers
        return (
            self.loop.prelude_layers
            + self.loop.core_layers * self.loop.num_loops
            + self.loop.coda_layers
        )

    @property
    def unique_layers(self) -> int:
        """Number of unique parameterized transformer block layers."""
        if not self.loop.enabled:
            return self.n_layers
        return self.loop.prelude_layers + self.loop.core_layers + self.loop.coda_layers

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.to_dict()
        if path.suffix in {".yaml", ".yml"}:
            path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        else:
            path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        data = dict(data)
        if isinstance(data.get("attention"), dict):
            data["attention"] = AttentionConfig(**data["attention"])
        if isinstance(data.get("moe"), dict):
            data["moe"] = MoEConfig(**data["moe"])
        if isinstance(data.get("loop"), dict):
            data["loop"] = LoopConfig(**data["loop"])
        return cls(**data)

    @classmethod
    def load(cls, path: str | Path) -> "ModelConfig":
        path = Path(path)
        raw = path.read_text(encoding="utf-8")
        if path.suffix in {".yaml", ".yml"}:
            return cls.from_dict(yaml.safe_load(raw))
        return cls.from_dict(json.loads(raw))


@dataclass
class TrainConfig:
    """Training hyperparameters tuned for local AMD ROCm GPUs and multi-GPU scaling."""

    run_name: str = "run"
    output_dir: str = "runs"
    seed: int = 42

    # Sequence / batch
    seq_len: int = 512
    micro_batch_size: int = 8
    grad_accum_steps: int = 4
    max_steps: int = 500
    max_tokens: int | None = None  # If set, overrides max_steps based on tokens/step

    # Optimizer & schedule
    optimizer: Literal["adamw", "muon_adamw"] = "adamw"
    learning_rate: float = 6e-4
    muon_lr: float = 2e-2
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    warmup_steps: int = 40
    lr_schedule: Literal["cosine", "wsd"] = "cosine"
    wsd_decay_frac: float = 0.2

    # Precision & ROCm memory controls
    dtype: Literal["bf16", "fp16", "fp32"] = "bf16"
    grad_checkpointing: bool = False
    compile_model: bool = False

    # Logging & checkpointing
    log_interval: int = 10
    eval_interval: int = 100
    eval_steps: int = 20
    save_interval: int = 250

    @property
    def tokens_per_step(self) -> int:
        return self.micro_batch_size * self.grad_accum_steps * self.seq_len

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
