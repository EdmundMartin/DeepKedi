#!/usr/bin/env bash
# ==============================================================================
# DeepKedi-v1 $20 RunPod Turnkey Training Pipeline
# Flagship: DeepKedi-216M-A98M-MLA-MoE (215.6M total / 97.6M active, 8 routed top-2 + 1 shared)
# Token Budget: 12.0B tokens (~55.6x total params, ~123x active params, ~3.0B tokens/expert!)
# Curriculum: 4-Domain Mix (General/Chat, Science, Code, Math) -> WSD Anneal -> SFT + GRPO RL
#
# Recommended RunPod GPUs for $20:
#   - 1x H100 SXM (80GB)  Community (~$2.69/hr): 12.0B tok (~6.3h) + SFT/RL (~1.0h) -> ~$19.60
#   - 1x RTX 5090 (32GB)  Community (~$0.69/hr): 13.8B tok (~24.5h) + SFT/RL (~3.5h) -> ~$19.30
#   - 1x B200     (180GB) Community (~$5.98/hr): 11.0B tok (~2.8h) + SFT/RL (~0.5h) -> ~$19.70
#
# Usage on RunPod (attach >= 80 GB persistent volume at /workspace):
#   bash runpod/launch.sh
# ==============================================================================
set -euo pipefail

PRESET="${PRESET:-deepkedi-216m-a98m-mla-moe}"
DATA_ROOT="${DATA_ROOT:-/workspace/deepkedi_data}"
RUN_DIR="${RUN_DIR:-/workspace/deepkedi_runs/${PRESET}}"
STAGE1_TOKENS="${STAGE1_TOKENS:-9600000000}"   # 9.6B tokens (80% of 12.0B budget)
STAGE2_TOKENS="${STAGE2_TOKENS:-2400000000}"   # 2.4B tokens (20% high-density annealing)
MAX_HOURS_STAGE1="${MAX_HOURS_STAGE1:-5.2}"    # Hard budget guard for H100 SXM
MAX_HOURS_STAGE2="${MAX_HOURS_STAGE2:-1.3}"
MICRO_BATCH="${MICRO_BATCH:-16}"               # 16 * 16 * 2048 = 524,288 tok/step (~18 GB VRAM)
GRAD_ACCUM="${GRAD_ACCUM:-16}"
NPROC="${NPROC:-1}"                            # Increase if renting multi-GPU pod

echo "=== [0/4] Installing DeepKedi & Verifying CUDA GPU ==="
pip install -q -e . hf_transfer
export HF_HUB_ENABLE_HF_TRANSFER=1
python3 -c "import torch; print('GPU:', torch.cuda.get_device_name(0), 'VRAM GB:', round(torch.cuda.get_device_properties(0).total_memory/1e9,1), 'BF16:', torch.cuda.is_bf16_supported())"

echo "=== [1/4] Preparing 4-Domain 32K Tokenizer + Stage 1 (9.6B) & Stage 2 (2.4B) Shards ==="
if [ ! -f "${DATA_ROOT}/stage1/mix_meta.json" ]; then
  python3 -u -m deepkedi.scripts.prepare_datamix \
    --output-dir "${DATA_ROOT}/stage1" \
    --mix stage1_pretrain \
    --train-tokens "${STAGE1_TOKENS}" \
    --val-tokens-per-domain 300000 \
    --tokens-per-shard 200000000 \
    --vocab-size 32768 \
    --bpe-docs-per-domain 5000
fi

if [ ! -f "${DATA_ROOT}/stage2/mix_meta.json" ]; then
  python3 -u -m deepkedi.scripts.prepare_datamix \
    --output-dir "${DATA_ROOT}/stage2" \
    --mix stage2_anneal \
    --train-tokens "${STAGE2_TOKENS}" \
    --val-tokens-per-domain 300000 \
    --tokens-per-shard 200000000 \
    --tokenizer-dir "${DATA_ROOT}/stage1/tokenizer"
fi

RUNNER="python3 -u"
if [ "${NPROC}" -gt 1 ]; then
  RUNNER="torchrun --nproc_per_node=${NPROC}"
fi

echo "=== [2/4] Stage 1 Pretraining (9.6B tokens, WSD Stable LR, 4-Domain Val) ==="
${RUNNER} -m deepkedi.scripts.train_runpod \
  --preset "${PRESET}" \
  --data-dir "${DATA_ROOT}/stage1" \
  --output-dir "${RUN_DIR}/stage1" \
  --stage pretrain \
  --seq-len 2048 \
  --micro-batch "${MICRO_BATCH}" \
  --grad-accum "${GRAD_ACCUM}" \
  --max-tokens "${STAGE1_TOKENS}" \
  --max-hours "${MAX_HOURS_STAGE1}" \
  --optimizer muon_adamw \
  --lr 8e-4 \
  --muon-lr 1.5e-2 \
  --schedule wsd \
  --wsd-decay-frac 0.05 \
  --dtype bf16 \
  --compile \
  --resume

echo "=== [3/4] Stage 2 Mid-Training Annealing (2.4B tokens: Chat + OpenStax/Stanford + Code + FineMath) ==="
${RUNNER} -m deepkedi.scripts.train_runpod \
  --preset "${PRESET}" \
  --data-dir "${DATA_ROOT}/stage2" \
  --output-dir "${RUN_DIR}/stage2" \
  --init-from "${RUN_DIR}/stage1/checkpoint_pretrain_final" \
  --stage anneal \
  --seq-len 2048 \
  --micro-batch "${MICRO_BATCH}" \
  --grad-accum "${GRAD_ACCUM}" \
  --max-tokens "${STAGE2_TOKENS}" \
  --max-hours "${MAX_HOURS_STAGE2}" \
  --optimizer muon_adamw \
  --lr 6e-4 \
  --muon-lr 1.2e-2 \
  --min-lr-ratio 0.02 \
  --schedule wsd \
  --dtype bf16 \
  --compile \
  --resume

echo "=== [4/4] Stage 3 Multi-Domain SFT (SmolTalk + Tulu-3 + OpenCodeInstruct + Hermes Tools) + GRPO RL ==="
python3 -u -m deepkedi.scripts.train_runpod \
  --preset "${PRESET}" \
  --data-dir "${DATA_ROOT}/stage2" \
  --output-dir "${RUN_DIR}/stage3" \
  --init-from "${RUN_DIR}/stage2/checkpoint_anneal_final" \
  --stage sft_rl \
  --seq-len 2048 \
  --micro-batch 8 \
  --grad-accum 4 \
  --lr 1.5e-4 \
  --sft-smoltalk 25000 \
  --sft-tulu3 15000 \
  --sft-code 12000 \
  --sft-tools 5000 \
  --sft-epochs 2 \
  --grpo-steps 80 \
  --dtype bf16

echo "=== [5/5] Exporting GGUF (Q8_0 for LM Studio / llama.cpp) ==="
GGUF_OUT="${RUN_DIR}/${PRESET}-q8_0.gguf"
python3 -u -m deepkedi.scripts.export_gguf \
  --checkpoint-dir "${RUN_DIR}/stage3/grpo/checkpoint_grpo" \
  --tokenizer-dir "${DATA_ROOT}/stage1/tokenizer" \
  --output "${GGUF_OUT}" \
  --out-type q8_0

if [ -n "${HF_REPO_ID:-}" ]; then
  echo "=== Uploading final safetensors, tokenizer, & GGUF to HuggingFace: ${HF_REPO_ID} ==="
  python3 -u -m deepkedi.scripts.push_to_hub \
    --checkpoint-dir "${RUN_DIR}/stage3/grpo/checkpoint_grpo" \
    --tokenizer-dir "${DATA_ROOT}/stage1/tokenizer" \
    --repo-id "${HF_REPO_ID}" \
    --gguf-path "${GGUF_OUT}" \
    --commit-message "Upload ${PRESET} (Stage 3 SFT+GRPO + Q8_0 GGUF)"
fi

echo "=== ALL DONE! Final checkpoint: ${RUN_DIR}/stage3/grpo/checkpoint_grpo | GGUF: ${GGUF_OUT} ==="
