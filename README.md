# DeepKedi

**DeepKedi** is a modular multipurpose LLM series and architecture-scaling research platform designed to train locally on AMD ROCm GPUs (verified on **Ryzen AI 9 HX 370 + Radeon 890M 15.4 GB VRAM, PyTorch 2.13 + ROCm 10.0**) and scale cleanly to multi-GPU clusters.

## Core Capabilities

1. **Wide Composable Architecture Zoo (8 Architectures, Looped vs. Non-Looped)**
   - `dense`: Modern Dense Transformer (GQA + RoPE + QK-Norm + SwiGLU + logit softcap)
   - `looped_dense`: Latent-Recurrent Looped Transformer (Prelude → Core × $K$ → Coda, gated input injection, AdaRMSNorm step conditioning, deep supervision, and dynamic test-time loop scaling $K_{\text{eval}} > K_{\text{train}}$)
   - `moe`: DeepSeek-V3 style Fine-Grained MoE (shared + top-$k$ routed SwiGLU experts + auxiliary-loss-free dynamic bias balancing)
   - `looped_moe`: Looped Sparse MoE with per-loop-step conditioned routing
   - `mla`: DeepSeek-V2/V3 Multi-Head Latent Attention (low-rank KV compression + decoupled RoPE)
   - `hybrid_gla`: Interleaved Gated Linear Attention (chunkwise parallel GLA + short causal conv1d) + full GQA
   - `looped_mla`: Recurrent Looped Transformer with compressed MLA attention
   - `mhc_dense`: Manifold-Constrained Hyper-Connections (Sinkhorn-Knopp doubly-stochastic multi-stream residuals)

2. **Tokenizer-Agnostic System + Thinking + Tool-Call Protocol**
   - `DeepKediTokenizer` wraps **any** HuggingFace tokenizer (`Qwen`, `Llama`, `GPT-2`, etc.) or trains a custom byte-level BPE tokenizer (with single-digit splitting for math/reasoning).
   - Canonical special tokens for `<|im_start|>`, `<|im_end|>`, `<|think|>`, `<|/think|>`, `<|tools|>`, `<|/tools|>`, `<|tool_call|>`, `<|/tool_call|>`, `<|tool_response|>`, `<|/tool_response|>`.
   - Exact assistant-only SFT loss masking (`labels = -100` for system/user/tool-response/headers) and deterministic output parsing for agent tool execution & RL reward shaping.

3. **Full Lifecycle: Pretrain → Scaling Laws → SFT → GRPO RL**
   - Real **FineWeb-Edu** streaming & memmap binary sharding with tokenizer-invariant **Bits-Per-Byte (BPB)** tracking.
   - **Muon + AdamW** hybrid optimizer + **Cosine / WSD** schedules.
   - Multi-benchmark evaluation: Val Loss / BPB, Test-Time Loop Scaling, Multi-Hop State Tracking (ID + OOD depth extrapolation), Associative Key-Value Recall, and verifiable Tool-Use Protocol accuracy.
   - Chinchilla-style power-law scaling fitter $L(C) = L_\infty + A \cdot C^{-\alpha}$.
   - End-to-end **SFT** + **GRPO** reinforcement learning with live verifiable tool execution rewards.

## Quickstart

```powershell
# 1. Prepare FineWeb-Edu binary shards & train custom 16K BPE tokenizer
.\.venv\Scripts\python.exe -m deepkedi.scripts.prepare_data --train-tokens 15000000 --val-tokens 600000

# 2. Run wide 8-architecture head-to-head bake-off (FineWeb-Edu + Test-Time Loop Scaling + Multi-Hop + Recall)
.\.venv\Scripts\python.exe -m deepkedi.scripts.benchmark_arch_zoo --scale nano --steps 250

# 3. Run multi-scale scaling ladder & fit power laws (Looped vs Non-Looped)
.\.venv\Scripts\python.exe -m deepkedi.scripts.run_scaling_ladder --archs dense looped_dense moe --scales tiny nano micro small

# 4. Post-train with SFT + GRPO RL on system prompts, thinking, & tool calling
.\.venv\Scripts\python.exe -m deepkedi.scripts.run_sft_rl_demo --checkpoint runs/scaling_ladder/looped_dense_micro/checkpoint_final

# 5. Interactive chat with live thinking & tool execution
.\.venv\Scripts\python.exe -m deepkedi.scripts.chat --checkpoint runs/post_train_sft_grpo/grpo/checkpoint_grpo --tokenizer-dir data/fineweb_edu/tokenizer
```

## RunPod \$20 Flagship Pipeline (`DeepKedi-216M-A98M-MLA-MoE`)

Train an overtrained **215.6M total / 97.6M active** DeepSeek-V3 style MLA-MoE (8 routed top-2 + 1 shared) on **12.0B–13.8B tokens** (`~55–64×` total params, `~122–141×` active params, `~3.0B+` tokens/expert) across a 4-domain **General/Chat + Science + Code + Math** curriculum for ~\$20 on RunPod (1× H100 SXM, RTX 5090, or B200):

```powershell
# Inspect exact GPU & budget math locally
.\.venv\Scripts\python.exe -m deepkedi.scripts.plan_runpod --budget 20 --gpu H100_SXM
```

```bash
# On RunPod (attach >= 80 GB persistent volume at /workspace):
bash runpod/launch.sh
```

