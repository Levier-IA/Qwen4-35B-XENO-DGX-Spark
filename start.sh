#!/usr/bin/env bash
# Launch Levier-IA/Qwen4-35B-A3B-XENO-v7e4 on DGX Spark (GB10 sm_121) with TensorFold.
#
# Zero-disk XNT1 mode-3 boot: downloads only the 75.45 GB .safetensors.xnt shards
# (0 B .safetensors unpack) and decodes/quantizes experts directly on the GB10 GPU.
#
# Usage:
#   ./start.sh                                 # download if needed, build if needed, serve on :8888
#   ./start.sh restart                         # stop and start again
#   DRY_RUN=1 ./start.sh                       # print the docker command and exit
#   UPGRADE_FROM_MODE1=1 ./start.sh            # upgrade a mode-1 .xnt dir in-place before boot
#   SIDECAR_PATH=/path/to/sidecar_dir SIDECAR_ALPHA=1.0 ./start.sh
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { printf '[%s] ERROR: %s\n' "$(date +%H:%M:%S)" "$*" >&2; exit 1; }
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }

MODE=start
case "${1:-}" in
  restart) MODE=restart; shift ;;
  help|-h|--help) usage; exit 0 ;;
esac

DRY=0; [[ "${DRY_RUN:-0}" == "1" ]] && DRY=1
USER_ARGS=("$@")

# Portable configuration defaults (override any via environment variable)
IMAGE="${IMAGE:-tensorfold:levier-xeno-v1}"
CONTAINER_NAME="${CONTAINER_NAME:-qwen4-35b-a3b-xeno}"
MODEL_REPO="${MODEL_REPO:-Levier-IA/Qwen4-35B-A3B-XENO-v7e4}"
MODELS_DIR="${MODELS_DIR:-./models}"
MODEL_DIR="${MODEL_DIR:-${MODELS_DIR}/${MODEL_REPO##*/}}"
SERVED_NAME="${SERVED_NAME:-Qwen4-35B-A3B-XENO}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8888}"

MAX_CONTEXT_LEN="${MAX_CONTEXT_LEN:-524288}"
MEMORY_RESERVE_GIB="${MEMORY_RESERVE_GIB:-2}"
KV_DTYPE="${KV_DTYPE:-fp8}"
PARALLEL="${PARALLEL:-8}"
MAX_TOKENS="${MAX_TOKENS:-8192}"
TEMPERATURE="${TEMPERATURE:-0.6}"
TOP_P="${TOP_P:-0.95}"
TOP_K="${TOP_K:-20}"
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-8}"
THINKING="${THINKING:-1}"
VISION="${VISION:-1}"
VISION_MAX_IMAGES="${VISION_MAX_IMAGES:-50}"
DFLASH="${DFLASH:-0}"
DECODE_GRAPH="${DECODE_GRAPH:-1}"
DRAFTS="${DRAFTS:-1}"
WAIT_TIMEOUT="${WAIT_TIMEOUT:-600}"

# GB10 / FlashNext tuned runtime flags
KV_PAGES="${KV_PAGES:-256}"
KV_PAGES_ALL="${KV_PAGES_ALL:-0}"
MTP_CONFIDENCE="${MTP_CONFIDENCE:--0.35}"
MTP_DRAFTS="${MTP_DRAFTS:-6}"
MTP_DRAFTS_GREEDY="${MTP_DRAFTS_GREEDY:-8}"
GRAPH_TAIL="${GRAPH_TAIL:-1}"
WINDOW_GRAPH_PARITY="${WINDOW_GRAPH_PARITY:-1}"
GATHER_EARLY="${GATHER_EARLY:-1}"
PREFILL_MTP_LEAN="${PREFILL_MTP_LEAN:-1}"
GDN_CHAIN_TPR="${GDN_CHAIN_TPR:-0}"
WARM_AHEAD="${WARM_AHEAD:-1}"
FUSED_SPLIT="${FUSED_SPLIT:-1}"
ATTN_LANES="${ATTN_LANES:-1}"
DENSE_FP8="${DENSE_FP8:-1}"
HC_FP8="${HC_FP8:-1}"
HEAD_FP8="${HEAD_FP8:-1}"
POOLED_FP8="${POOLED_FP8:-1}"
MOE_DECODE_FP8="${MOE_DECODE_FP8:-1}"
QMMF_HALF_BN="${QMMF_HALF_BN:-1}"
CHUNK="${CHUNK:-4352}"
PREFILL_SHARE="${PREFILL_SHARE:-0.68}"

API_HOST="$HOST"; [[ "$HOST" == "0.0.0.0" || "$HOST" == "::" ]] && API_HOST="127.0.0.1"
URL="http://${API_HOST}:${PORT}"

running() { [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null || true)" == "true" ]]; }
served_name() {
  curl -sf --max-time 5 "$URL/v1/models" 2>/dev/null |
    python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null
}

# Resolve model directory to absolute path without requiring it to exist yet
MODEL_DIR_ABS="$(python3 -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$MODEL_DIR")"

if (( ! DRY )); then
  mkdir -p "$MODELS_DIR"
  command -v docker >/dev/null || die "docker is not installed"

  if [[ "$MODE" == "start" ]] && running; then
    log "$CONTAINER_NAME is already running (model: $(served_name || echo starting), port $PORT)."
    log "Use ./start.sh restart to restart it, or ./stop.sh to stop it."
    exit 0
  fi

  # Optional in-place upgrade from XNT1 mode 1 to mode 3 (v7e4)
  if [[ "${UPGRADE_FROM_MODE1:-0}" == "1" ]]; then
    [[ -d "$MODEL_DIR_ABS" ]] || die "UPGRADE_FROM_MODE1=1 requires existing MODEL_DIR=$MODEL_DIR_ABS"
    [[ -f "./scripts/upgrade_xnt_mode3.py" ]] || die "Missing scripts/upgrade_xnt_mode3.py"
    log "Upgrading XNT1 mode-1 shards in $MODEL_DIR_ABS to mode 3 (v7e4)..."
    python3 ./scripts/upgrade_xnt_mode3.py --dir "$MODEL_DIR_ABS"
  fi

  # Auto-download MODEL_REPO via huggingface_hub + hf_transfer (0 B .safetensors unpack)
  if [[ ! -f "$MODEL_DIR_ABS/config.json" ]]; then
    log "Downloading $MODEL_REPO -> $MODEL_DIR_ABS (using huggingface_hub + hf_transfer)..."
    mkdir -p "$MODEL_DIR_ABS"
    HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}" \
      python3 - "$MODEL_REPO" "$MODEL_DIR_ABS" <<'PY'
import sys
from huggingface_hub import snapshot_download

repo_id, local_dir = sys.argv[1], sys.argv[2]
snapshot_download(
    repo_id=repo_id,
    local_dir=local_dir,
    local_dir_use_symlinks=False,
)
PY
  fi
  [[ -f "$MODEL_DIR_ABS/config.json" ]] || die "Model config.json not found in $MODEL_DIR_ABS"

  # Build TensorFold Docker image if missing
  if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    [[ -f "./TensorFold/Dockerfile" ]] || die "Docker image '$IMAGE' not found and TensorFold/Dockerfile is missing."
    log "Building Docker image '$IMAGE' from TensorFold/Dockerfile..."
    docker build -t "$IMAGE" -f ./TensorFold/Dockerfile ./TensorFold
  fi
fi

# DFlash2 is single-GPU only and incompatible with TF_FLASHNEXT_DECODE_GRAPH=1
if [[ "$DFLASH" == "1" ]]; then
  DECODE_GRAPH=0
fi

SERVE_ARGS=(
  --name "$SERVED_NAME"
  --host "$HOST"
  --port "$PORT"
  --context "$MAX_CONTEXT_LEN"
  --kv-cache "$KV_DTYPE"
  --parallel "$PARALLEL"
  --max-tokens "$MAX_TOKENS"
  --temperature "$TEMPERATURE"
  --top-p "$TOP_P"
  --top-k "$TOP_K"
  --backend cuda
)
[[ -n "$PROMPT_CACHE_GIB" ]] && SERVE_ARGS+=(--prompt-cache-gib "$PROMPT_CACHE_GIB")
if [[ "$THINKING" == "1" ]]; then SERVE_ARGS+=(--thinking); else SERVE_ARGS+=(--no-thinking); fi
[[ "$DRAFTS" == "1" ]] || SERVE_ARGS+=(--no-drafts)
if [[ "$VISION" == "1" ]]; then SERVE_ARGS+=(--vision --vision-max-images "$VISION_MAX_IMAGES"); fi

EXTRA_MOUNTS=()
EXTRA_ENV=()

# Optional Universal Lossless Low-Rank Sidecar directory
# Must contain sidecar.json, sidecar.safetensors, and alpha.txt (or bank.json).
if [[ -n "${SIDECAR_PATH:-}" ]]; then
  SIDECAR_ABS="$(python3 -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$SIDECAR_PATH")"
  if (( ! DRY )); then
    [[ -d "$SIDECAR_ABS" ]] || die "SIDECAR_PATH=$SIDECAR_ABS is not a directory"
  fi
  EXTRA_MOUNTS+=(-v "${SIDECAR_ABS}:/sidecar:ro")
  EXTRA_ENV+=(-e "TF_FLASHNEXT_SIDECAR_PATH=/sidecar")
  if [[ -n "${SIDECAR_ALPHA:-}" ]]; then
    EXTRA_ENV+=(-e "TF_FLASHNEXT_SIDECAR_ALPHA=${SIDECAR_ALPHA}")
  fi
fi

if (( DFLASH )) && [[ -n "${DFLASH_DIR:-}" ]]; then
  DFLASH_ABS="$(python3 -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$DFLASH_DIR")"
  EXTRA_MOUNTS+=(-v "${DFLASH_ABS}:/dflash2:ro")
  EXTRA_ENV+=(-e "TF_FLASHNEXT_TAP=${DFLASH_TAP:-6}")
  SERVE_ARGS+=(--drafter /dflash2)
fi

if [[ -n "${XNT_CPU_ONLY:-}" ]]; then
  EXTRA_ENV+=(-e "TENSORFOLD_XNT_CPU_ONLY=${XNT_CPU_ONLY}")
fi

if (( ! DRY )) && docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  ./stop.sh
fi

DOCKER_CMD=(
  docker run -d
  --name "$CONTAINER_NAME"
  --gpus all
  --ipc=host
  --network host
  --restart unless-stopped
  --entrypoint tensorfold-native
  -v "${MODEL_DIR_ABS}:/model:ro"
  "${EXTRA_MOUNTS[@]}"
  -e "TENSORFOLD_MEMORY_RESERVE_GIB=${MEMORY_RESERVE_GIB}"
  -e "TF_FLASHNEXT_KV_PAGES=${KV_PAGES}"
  -e "TF_FLASHNEXT_KV_PAGES_ALL=${KV_PAGES_ALL}"
  -e "TF_FLASHNEXT_CONFIDENCE=${MTP_CONFIDENCE}"
  -e "TF_FLASHNEXT_DRAFTS=${MTP_DRAFTS}"
  -e "TF_FLASHNEXT_DRAFTS_GREEDY=${MTP_DRAFTS_GREEDY}"
  -e "TF_FLASHNEXT_GRAPH_TAIL=${GRAPH_TAIL}"
  -e "TF_FLASHNEXT_DECODE_GRAPH=${DECODE_GRAPH}"
  -e "TF_FLASHNEXT_WINDOW_GRAPH_PARITY=${WINDOW_GRAPH_PARITY}"
  -e "TF_FLASHNEXT_GATHER_EARLY=${GATHER_EARLY}"
  -e "TF_FLASHNEXT_PREFILL_MTP_LEAN=${PREFILL_MTP_LEAN}"
  -e "TF_FLASHNEXT_GDN_CHAIN_TPR=${GDN_CHAIN_TPR}"
  -e "TF_FLASHNEXT_WARM_AHEAD=${WARM_AHEAD}"
  -e "TF_FLASHNEXT_FUSED_SPLIT=${FUSED_SPLIT}"
  -e "TF_FLASHNEXT_ATTN_LANES=${ATTN_LANES}"
  -e "TF_FLASHNEXT_DENSE_FP8=${DENSE_FP8}"
  -e "TF_FLASHNEXT_HC_FP8=${HC_FP8}"
  -e "TF_FLASHNEXT_HEAD_FP8=${HEAD_FP8}"
  -e "TF_FLASHNEXT_POOLED_FP8=${POOLED_FP8}"
  -e "TF_FLASHNEXT_MOE_DECODE_FP8=${MOE_DECODE_FP8}"
  -e "TF_QMMF_HALF_BN=${QMMF_HALF_BN}"
  -e "TF_FLASHNEXT_CHUNK=${CHUNK}"
  -e "TENSORFOLD_PREFILL_SHARE=${PREFILL_SHARE}"
  "${EXTRA_ENV[@]}"
  "$IMAGE"
  serve /model "${SERVE_ARGS[@]}" "${USER_ARGS[@]}"
)

if (( DRY )); then
  printf 'DRY_RUN:'
  printf ' %q' "${DOCKER_CMD[@]}"
  echo
  exit 0
fi

if [[ "${DROP_CACHES:-1}" == "1" ]]; then
  sudo -n sh -c 'sync && echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null || true
fi

log "Starting $CONTAINER_NAME ($MODEL_REPO) on $HOST:$PORT (ctx=$MAX_CONTEXT_LEN, parallel=$PARALLEL)..."
"${DOCKER_CMD[@]}" >/dev/null

log "Waiting for $URL/v1/models (timeout ${WAIT_TIMEOUT}s)..."
deadline=$((SECONDS + WAIT_TIMEOUT))
until curl -sf --max-time 3 "$URL/v1/models" >/dev/null 2>&1; do
  if ! running; then
    docker logs --tail 40 "$CONTAINER_NAME" >&2 || true
    die "$CONTAINER_NAME exited unexpectedly"
  fi
  if (( SECONDS >= deadline )); then
    docker logs --tail 40 "$CONTAINER_NAME" >&2 || true
    die "Timed out waiting for $URL/v1/models"
  fi
  sleep 1
done

log "Ready! Model $(served_name) is serving at http://${API_HOST}:${PORT}/v1"
