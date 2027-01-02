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
IS_512=0
case " ${DK_TRAIN_ARGS:-} " in
  *" --image-size 512 "*) IS_512=1 ;;
esac
if [ "${IS_512}" = "1" ]; then
  PRESET_MIX="${DK_EMBED_MIX:-highres_100k}"
  TEACHER_MODEL="${DK_EMBED_TEACHER:-google/siglip2-so400m-patch16-512}"
  TEACHER_BS="${DK_TEACHER_BS:-128}"
  EVAL_BS="64"
else
  PRESET_MIX="${DK_EMBED_MIX:-milestone2_400k}"
  TEACHER_MODEL="${DK_EMBED_TEACHER:-google/siglip2-so400m-patch16-256}"
  TEACHER_BS="${DK_TEACHER_BS:-256}"
  EVAL_BS="128"
fi

mkdir -p "${OUT_DIR}" "${DATA_DIR}"

export HF_HUB_DISABLE_SYMLINKS_WARNING=1
export TOKENIZERS_PARALLELISM=true

# Resolve tokenizer + optional warm-start from DK_INIT_RUN:
#   - Dual-encoder run (checkpoint_best/model.safetensors + embed_config.json) -> --init-from (Phase 1.5 high-res adapt)
#   - LLM run (checkpoint_anneal_final / checkpoint_pretrain_final / latest)     -> --init-text-emb-from (SVD warm-start)
TOK_ARG=""
WARMSTART_ARG=""
if [ -n "${DK_INIT_RUN:-}" ]; then
  INIT_BASE="/workspace/init_synced/${DK_INIT_RUN}"
  if [ -d "${INIT_BASE}/tokenizer" ]; then
    TOK_ARG="--tokenizer-dir ${INIT_BASE}/tokenizer"
  fi
  if [ -f "${INIT_BASE}/checkpoint_best/model.safetensors" ] && [ -f "${INIT_BASE}/checkpoint_best/embed_config.json" ]; then
    WARMSTART_ARG="--init-from ${INIT_BASE}/checkpoint_best"
  elif [ -f "${INIT_BASE}/checkpoint_final/model.safetensors" ] && [ -f "${INIT_BASE}/checkpoint_final/embed_config.json" ]; then
    WARMSTART_ARG="--init-from ${INIT_BASE}/checkpoint_final"
  elif [ -f "${INIT_BASE}/checkpoint_anneal_final/model.safetensors" ]; then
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

NEED_TEACHER=1
case " ${DK_TRAIN_ARGS:-} " in
  *" --distill-weight 0 "*|*" --distill-weight 0.0 "*) NEED_TEACHER=0 ;;
esac
if [ "${DK_SKIP_TEACHER_CACHE:-0}" = "1" ]; then
  NEED_TEACHER=0
fi

TEACHER_DONE=0
if [ -f "${DATA_DIR}/teacher_cache/meta.json" ]; then
  TEACHER_DONE=$(python3 -c "import json; m=json.load(open('${DATA_DIR}/teacher_cache/meta.json')); print(1 if m.get('completed_rows',0) >= m.get('total_rows',1) > 0 else 0)" 2>/dev/null || echo 0)
fi

if [ ! -f "${DATA_DIR}/train_manifest.jsonl" ]; then
  log "preparing ${PRESET_MIX} + teacher cache (${TEACHER_MODEL}, bs=${TEACHER_BS}) -> ${DATA_DIR}"
  SKIP_TC_ARG=""
  [ "${NEED_TEACHER}" = "0" ] && SKIP_TC_ARG="--skip-teacher-cache"
  # shellcheck disable=SC2086
  python3 -u -m deepkedi.scripts.prepare_embed_datamix \
    --preset "${PRESET_MIX}" \
    --output-dir "${DATA_DIR}" \
    --teacher "${TEACHER_MODEL}" \
    --teacher-batch-size "${TEACHER_BS}" \
    --dtype bf16 ${SKIP_TC_ARG}
elif [ "${NEED_TEACHER}" = "1" ] && [ "${TEACHER_DONE}" = "0" ]; then
  log "resuming/finishing teacher cache (${TEACHER_MODEL}, bs=${TEACHER_BS}) on prebuilt packs at ${DATA_DIR}"
  python3 -u -m deepkedi.scripts.prepare_embed_datamix \
    --preset "${PRESET_MIX}" \
    --output-dir "${DATA_DIR}" \
    --teacher "${TEACHER_MODEL}" \
    --teacher-batch-size "${TEACHER_BS}" \
    --dtype bf16 \
    --teacher-cache-only
  if [ -n "${DK_DATA_REPO:-}" ] && [ -n "${DK_DATA_SUBDIR:-}" ]; then
    log "syncing completed teacher_cache back to hf://datasets/${DK_DATA_REPO}/${DK_DATA_SUBDIR}/teacher_cache ..."
    python3 - <<'EOF' || log "teacher_cache sync back failed (non-fatal)"
import os
from huggingface_hub import HfApi
HfApi().upload_folder(
    folder_path=os.path.join(os.environ["DK_DATA_DIR"], "teacher_cache"),
    repo_id=os.environ["DK_DATA_REPO"],
    repo_type="dataset",
    path_in_repo=f"{os.environ['DK_DATA_SUBDIR'].strip('/')}/teacher_cache",
    commit_message="Upload completed SigLIP-2 teacher cache from pod",
)
print("teacher_cache synced back to dataset repo!")
EOF
  fi
else
  log "reusing complete dataset + teacher cache at ${DATA_DIR} (zero unpack for binary packs)"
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
    --batch-size "${EVAL_BS}" \
    --dtype bf16 \
    --output-json "${OUT_DIR}/benchmark_results.json" \
    --output-md "${OUT_DIR}/BENCHMARKS.md" || log "benchmark suite failed (non-fatal)"
fi

log "cloud embed pipeline complete!"
