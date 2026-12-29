#!/usr/bin/env bash
# Runs inside a RunPod GPU pod via cloud.py launch --command "bash cloud/run_embed_pod.sh".
# 1. Builds the 4-pillar Milestone 2 (400K) mix + SigLIP-2 So400m memmap cache directly on-pod
#    (or reuses an existing cache if already present under DK_DATA_DIR).
# 2. Trains DeepKedi-Embed-Base with zero-VRAM SigLIP-2 distillation + SVD text warm-start
#    from DK_INIT_RUN (e.g. deepkedi_404m_s1 in edededdy/deepkedi-runs), auto-resuming from
#    checkpoint_latest/training_state.pt if synced from a prior pod.
# 3. Runs the full GPU benchmark suite (3-domain retrieval + MRL + zero-shot + k-NN probe)
#    and saves BENCHMARKS.md + benchmark_results.json right into checkpoints/${DK_RUN}/ before
#    bootstrap.sh performs final HF sync to DK_RUNS_REPO and self-terminates.
set -euo pipefail

log() { echo "[deepkedi-embed $(date -u +%H:%M:%S)] $*"; }

OUT_DIR="checkpoints/${DK_RUN}"
DATA_DIR="${DK_DATA_DIR:-data/embed_4pillar_400k}"
PRESET_MIX="${DK_EMBED_MIX:-milestone2_400k}"
TEACHER_MODEL="${DK_EMBED_TEACHER:-google/siglip2-so400m-patch16-256}"
TEACHER_BS="${DK_TEACHER_BS:-256}"

mkdir -p "${OUT_DIR}" "${DATA_DIR}"

export HF_HUB_DISABLE_SYMLINKS_WARNING=1
export TOKENIZERS_PARALLELISM=true

# Resolve tokenizer + read-only SVD warm-start weights from DK_INIT_RUN (e.g. deepkedi_404m_s1)
TOK_ARG=""
WARMSTART_ARG=""
if [ -n "${DK_INIT_RUN:-}" ]; then
  INIT_BASE="/workspace/init_synced/${DK_INIT_RUN}"
  if [ -d "${INIT_BASE}/tokenizer" ]; then
    TOK_ARG="--tokenizer-dir ${INIT_BASE}/tokenizer"
  fi
  if [ -f "${INIT_BASE}/checkpoint_anneal_final/model.safetensors" ]; then
    WARMSTART_ARG="--init-text-emb-from ${INIT_BASE}/checkpoint_anneal_final"
  elif [ -f "${INIT_BASE}/checkpoint_pretrain_final/model.safetensors" ]; then
    WARMSTART_ARG="--init-text-emb-from ${INIT_BASE}/checkpoint_pretrain_final"
  elif [ -f "${INIT_BASE}/latest/model.safetensors" ]; then
    WARMSTART_ARG="--init-text-emb-from ${INIT_BASE}/latest"
  fi
fi

# Fallback tokenizer from restored checkpoint if resuming without DK_INIT_RUN
if [ -z "${TOK_ARG}" ] && [ -d "${OUT_DIR}/tokenizer" ]; then
  TOK_ARG="--tokenizer-dir ${OUT_DIR}/tokenizer"
fi

# Step 1: Unpack pre-tarred dataset from DK_DATA_REPO (if present) OR build on-pod
if [ -f "${DATA_DIR}/manifests.tar" ] && [ ! -f "${DATA_DIR}/train_manifest.jsonl" ]; then
  log "unpacking pre-tarred 4-pillar dataset at ${DATA_DIR} in parallel..."
  tar -xf "${DATA_DIR}/manifests.tar" -C "${DATA_DIR}"
  rm -f "${DATA_DIR}/manifests.tar"
fi
if [ -d "${DATA_DIR}/image_tars" ]; then
  log "extracting image tarballs in parallel (8 cores)..."
  find "${DATA_DIR}/image_tars" -maxdepth 1 -name '*.tar' -print0 \
    | xargs -0 -n 1 -P 8 -I{} sh -c 'tar -xf "$1" -C "$2" && rm -f "$1"' _ {} "${DATA_DIR}"
  rmdir "${DATA_DIR}/image_tars" 2>/dev/null || true
  log "unpack complete!"
fi

if [ ! -f "${DATA_DIR}/teacher_cache/meta.json" ] || [ ! -f "${DATA_DIR}/train_manifest.jsonl" ]; then
  log "preparing ${PRESET_MIX} + teacher cache (${TEACHER_MODEL}, bs=${TEACHER_BS}) -> ${DATA_DIR}"
  python3 -u -m deepkedi.scripts.prepare_embed_datamix \
    --preset "${PRESET_MIX}" \
    --output-dir "${DATA_DIR}" \
    --teacher "${TEACHER_MODEL}" \
    --teacher-batch-size "${TEACHER_BS}" \
    --dtype bf16
else
  log "reusing existing 4-pillar mix + teacher cache at ${DATA_DIR}"
fi

# Step 2: Train DeepKedi-Embed-Base (auto-resumes if checkpoint_latest/training_state.pt exists)
RESUME_ARG=""
if [ -f "${OUT_DIR}/checkpoint_latest/training_state.pt" ]; then
  RESUME_ARG="--resume"
  log "found synced checkpoint_latest/training_state.pt -> resuming!"
fi

log "launching train_local_embed -> ${OUT_DIR}"
# shellcheck disable=SC2086
python3 -u -m deepkedi.scripts.train_local_embed \
  --dataset mix \
  --mix-dir "${DATA_DIR}" \
  --output-dir "${OUT_DIR}" \
  ${TOK_ARG} \
  ${WARMSTART_ARG} \
  ${DK_TRAIN_ARGS} \
  ${RESUME_ARG}

# Step 3: Full GPU Benchmark Suite on checkpoint_best (writes BENCHMARKS.md + JSON into OUT_DIR)
BEST_CKPT="${OUT_DIR}/checkpoint_best"
[ -d "${BEST_CKPT}" ] || BEST_CKPT="${OUT_DIR}/checkpoint_final"
if [ -d "${BEST_CKPT}" ]; then
  log "running full benchmark suite on ${BEST_CKPT}"
  python3 -u -m deepkedi.scripts.eval_embed_benchmarks \
    --checkpoint "${BEST_CKPT}" \
    --tokenizer-dir "${OUT_DIR}/tokenizer" \
    --mix-dir "${DATA_DIR}" \
    --zero-shot cifar10 cifar100 stl10 pets food101 flowers102 \
    --knn-probe cifar100 pets \
    --max-zs-samples 2000 \
    --max-knn-train 4000 \
    --batch-size 128 \
    --dtype bf16 \
    --output-json "${OUT_DIR}/benchmark_results.json" \
    --output-md "${OUT_DIR}/BENCHMARKS.md" || log "benchmark suite failed (non-fatal)"
fi

log "cloud embed pipeline complete!"
