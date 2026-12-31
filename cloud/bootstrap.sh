#!/usr/bin/env bash
# Runs inside a RunPod pod (started by cloud.py launch). Clones DeepKedi at a fixed commit,
# either downloads prebuilt shards from DK_DATA_REPO OR builds the 4-domain mix on-pod via
# DK_BUILD_MIX, restores any prior synced checkpoint for auto-resume, runs training (or DK_CMD),
# syncs checkpoints + logs to DK_RUNS_REPO every DK_SYNC_MINUTES, and self-terminates.
#
# Environment (set by cloud.py):
#   DK_REPO DK_REF DK_RUN DK_DATA_REPO DK_DATA_NAME DK_BUILD_MIX DK_BUILD_TOKENS DK_BUILD_VOCAB
#   DK_RUNS_REPO DK_INIT_RUN DK_TRAIN_ARGS DK_SYNC_MINUTES DK_MAX_HOURS DK_AUTOTERMINATE DK_CMD
#   HF_TOKEN; RunPod injects RUNPOD_POD_ID and pod-scoped RUNPOD_API_KEY.
set -uo pipefail
mkdir -p /workspace && cd /workspace
exec > >(tee -a /workspace/bootstrap.log) 2>&1
log() { echo "[deepkedi $(date -u +%H:%M:%S)] $*"; }
log "pod ${RUNPOD_POD_ID:-?} starting run ${DK_RUN} at ${DK_REF}"

DONE=/workspace/.deepkedi-done

terminate() {
  python3 - <<'EOF' || log "could not upload bootstrap.log"
import os
from huggingface_hub import HfApi
run = os.environ["DK_RUN"]
HfApi().upload_file(
    path_or_fileobj="/workspace/bootstrap.log",
    path_in_repo=f"{run}/bootstrap.log",
    repo_id=os.environ["DK_RUNS_REPO"],
    commit_message=f"{run}: bootstrap log ({os.environ.get('RUNPOD_POD_ID', '?')})",
)
EOF
  [ "${DK_AUTOTERMINATE:-1}" = "1" ] || { log "auto-terminate off; pod left running"; return; }
  log "terminating pod ${RUNPOD_POD_ID:-?} (pod API key $([ -n "${RUNPOD_API_KEY:-}" ] && echo present || echo MISSING))"
  curl -fsS -X POST "https://api.runpod.io/graphql?api_key=${RUNPOD_API_KEY:-}" -H "Content-Type: application/json" \
      -d "{\"query\": \"mutation { podTerminate(input: {podId: \\\"${RUNPOD_POD_ID:-}\\\"}) }\"}" | tee /dev/stderr \
      | grep -q '"errors"' && log "GraphQL terminate returned errors" || { sleep 60; log "terminate requested"; }
  curl -fsS -X DELETE "https://api.runpod.io/v2/pods/${RUNPOD_POD_ID:-}" -H "Authorization: Bearer ${RUNPOD_API_KEY:-}" \
    || log "REST terminate failed too: stop it with cloud.py terminate"
}

if [ -f "$DONE" ]; then
  log "run ${DK_RUN} already finished on this pod"
  terminate
  log "still running after terminate attempts; idling (terminate with cloud.py)"
  exec sleep infinity
fi

command -v git >/dev/null && command -v curl >/dev/null || { apt-get update -qq && apt-get install -y -qq git curl >/dev/null; }
[ -d DeepKedi/.git ] || git clone -q "$DK_REPO" DeepKedi
cd DeepKedi && git fetch -q origin && git checkout -q "$DK_REF" || { log "cannot check out $DK_REF"; terminate; exit 1; }

export HF_HUB_ENABLE_HF_TRANSFER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
pip install -q --root-user-action=ignore -e . hf_transfer || { log "pip install failed"; terminate; exit 1; }
nvidia-smi || log "nvidia-smi failed"
python3 -c "import torch; print('torch', torch.__version__, '| gpu', torch.cuda.get_device_name(0))" || { log "CUDA check failed"; terminate; exit 1; }

OUT_DIR="checkpoints/${DK_RUN}"
mkdir -p "${OUT_DIR}"

# Optional: pull weights & tokenizer from a previous stage run (e.g. Stage 1 -> Stage 2 anneal or SFT)
INIT_FLAG=""
TOK_OVERRIDE=""
if [ -n "${DK_INIT_RUN:-}" ]; then
  log "restoring init weights + tokenizer from ${DK_RUNS_REPO}/${DK_INIT_RUN}"
  python3 - <<'EOF' || { log "init run download failed"; terminate; exit 1; }
import os
from huggingface_hub import snapshot_download
init_run, repo = os.environ["DK_INIT_RUN"], os.environ["DK_RUNS_REPO"]
snapshot_download(
    repo,
    allow_patterns=[
        f"{init_run}/checkpoint_*_final/*",
        f"{init_run}/checkpoint_best/*",
        f"{init_run}/checkpoint_final/*",
        f"{init_run}/latest/*",
        f"{init_run}/tokenizer/*",
        f"{init_run}/*.json",
    ],
    local_dir="/workspace/init_synced",
)
EOF
  INIT_BASE="/workspace/init_synced/${DK_INIT_RUN}"
  if [ -d "${INIT_BASE}/checkpoint_anneal_final" ]; then
    INIT_FLAG="--init-from ${INIT_BASE}/checkpoint_anneal_final"
  elif [ -d "${INIT_BASE}/checkpoint_pretrain_final" ]; then
    INIT_FLAG="--init-from ${INIT_BASE}/checkpoint_pretrain_final"
  elif [ -d "${INIT_BASE}/latest" ]; then
    INIT_FLAG="--init-from ${INIT_BASE}/latest"
  fi
  if [ -d "${INIT_BASE}/tokenizer" ]; then
    TOK_OVERRIDE="--tokenizer-dir ${INIT_BASE}/tokenizer"
  fi
fi

# Dataset preparation: either download from private HF dataset repo OR build 4-domain mix directly on pod
export DK_DATA_DIR="data/${DK_DATA_NAME:-mix}"
if [ -n "${DK_DATA_REPO:-}" ]; then
  log "downloading dataset from ${DK_DATA_REPO} (subdir='${DK_DATA_SUBDIR:-}') -> ${DK_DATA_DIR}"
  python3 - <<'EOF' || { log "data download failed"; terminate; exit 1; }
import os
from huggingface_hub import snapshot_download
subdir = os.environ.get("DK_DATA_SUBDIR", "").strip("/")
allow = [f"{subdir}/**"] if subdir else None
snapshot_download(
    os.environ["DK_DATA_REPO"],
    repo_type="dataset",
    allow_patterns=allow,
    local_dir=os.environ["DK_DATA_DIR"],
)
print("dataset downloaded:", os.environ["DK_DATA_DIR"])
EOF
  if [ -n "${DK_DATA_SUBDIR:-}" ] && [ -d "${DK_DATA_DIR}/${DK_DATA_SUBDIR}" ]; then
    export DK_DATA_DIR="${DK_DATA_DIR}/${DK_DATA_SUBDIR}"
  fi
  log "dataset ready at ${DK_DATA_DIR}"
elif [ -n "${DK_BUILD_MIX:-}" ] && [ ! -f "${DK_DATA_DIR}/mix_meta.json" ]; then
  log "building 4-domain mix '${DK_BUILD_MIX}' (${DK_BUILD_TOKENS} tokens) directly on pod..."
  # shellcheck disable=SC2086
  python3 -u -m deepkedi.scripts.prepare_datamix \
    --output-dir "${DK_DATA_DIR}" \
    --mix "${DK_BUILD_MIX}" \
    --train-tokens "${DK_BUILD_TOKENS}" \
    --val-tokens-per-domain 300000 \
    --tokens-per-shard 200000000 \
    --vocab-size "${DK_BUILD_VOCAB:-32768}" \
    --bpe-docs-per-domain 5000 ${TOK_OVERRIDE} \
    2>&1 | tee -a "${OUT_DIR}/${DK_RUN}.out" || { log "data mix build failed"; terminate; exit 1; }
fi

# Copy tokenizer into OUT_DIR so every synced run is self-contained (for Stage 2 / GGUF / local chat!)
if [ -d "${DK_DATA_DIR}/tokenizer" ] && [ ! -d "${OUT_DIR}/tokenizer" ]; then
  cp -r "${DK_DATA_DIR}/tokenizer" "${OUT_DIR}/tokenizer"
fi

# Auto-resume from any previously synced checkpoint for THIS run
RESUME_FLAG=""
python3 - <<'EOF'
import os, shutil
from huggingface_hub import snapshot_download
run, repo = os.environ["DK_RUN"], os.environ["DK_RUNS_REPO"]
try:
    d = snapshot_download(
        repo,
        allow_patterns=[
            f"{run}/latest/*",
            f"{run}/checkpoint_latest/*",
            f"{run}/checkpoint_best/*",
            f"{run}/tokenizer/*",
            f"{run}/metrics_*.jsonl",
            f"{run}/{run}.out",
        ],
        ignore_patterns=["*.tmp"],
        local_dir="/workspace/synced",
    )
    src = os.path.join(d, run)
    if os.path.isdir(src):
        shutil.copytree(src, os.path.join("checkpoints", run), dirs_exist_ok=True)
        print("restored run state:", sorted(os.listdir(src)))
except Exception as e:
    print("nothing to restore:", type(e).__name__)
EOF
[ -f "${OUT_DIR}/latest/trainer_state.pt" ] && RESUME_FLAG="--resume" && log "resuming from synced latest checkpoint"

sync_outputs() {
  python3 - <<'EOF' || log "sync failed (will retry)"
import os
from huggingface_hub import HfApi
run = os.environ["DK_RUN"]
HfApi().upload_folder(
    repo_id=os.environ["DK_RUNS_REPO"],
    folder_path=os.path.join("checkpoints", run),
    path_in_repo=run,
    ignore_patterns=["*.tmp"],
    commit_message=f"{run}: sync",
)
EOF
}

( while sleep $(( ${DK_SYNC_MINUTES:-30} * 60 )); do sync_outputs; done ) &
SYNC_PID=$!

# Compute integer seconds for timeout (supports fractional hours like 5.5)
MAX_SECS=$(python3 -c "import os; print(max(60, int(float(os.environ.get('DK_MAX_HOURS', '6')) * 3600)))")

if [ -n "${DK_CMD:-}" ]; then
  log "custom command: ${DK_CMD}"
  timeout --signal=INT --kill-after=600 "${MAX_SECS}" bash -c "${DK_CMD}" 2>&1 | tee -a "${OUT_DIR}/${DK_RUN}.out"
else
  log "train_runpod --data-dir ${DK_DATA_DIR} --output-dir ${OUT_DIR} ${DK_TRAIN_ARGS} ${INIT_FLAG} ${RESUME_FLAG}"
  # shellcheck disable=SC2086
  timeout --signal=INT --kill-after=600 "${MAX_SECS}" \
    python3 -u -W ignore -m deepkedi.scripts.train_runpod \
      --data-dir "${DK_DATA_DIR}" \
      --output-dir "${OUT_DIR}" \
      ${DK_TRAIN_ARGS} ${INIT_FLAG} ${RESUME_FLAG} \
    2>&1 | tee -a "${OUT_DIR}/${DK_RUN}.out"
fi
STATUS=${PIPESTATUS[0]}

[ "$STATUS" = "124" ] && log "hit the ${DK_MAX_HOURS}h limit; relaunch the same run to resume cleanly"
log "job exited with status ${STATUS}; running final sync"
kill "$SYNC_PID" 2>/dev/null
[ "$STATUS" = "0" ] && touch "${OUT_DIR}/DONE"
sync_outputs
[ "$STATUS" = "0" ] && touch "$DONE"
terminate
[ -f "$DONE" ] && { log "idling after a finished run (terminate with cloud.py)"; exec sleep infinity; }
