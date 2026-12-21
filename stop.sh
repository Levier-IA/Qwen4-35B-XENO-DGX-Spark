#!/usr/bin/env bash
# Stop and remove the Qwen4-35B-A3B-XENO TensorFold container.
set -euo pipefail

CONTAINER_NAME="${CONTAINER_NAME:-qwen4-35b-a3b-xeno}"
STOP_TIMEOUT="${STOP_TIMEOUT:-30}"

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }

if ! docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  log "No container named $CONTAINER_NAME: nothing to stop"
  exit 0
fi

if [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME")" == "true" ]]; then
  log "Stopping $CONTAINER_NAME (up to ${STOP_TIMEOUT}s)..."
  docker stop -t "$STOP_TIMEOUT" "$CONTAINER_NAME" >/dev/null
fi

docker rm -f "$CONTAINER_NAME" >/dev/null
log "Stopped and removed $CONTAINER_NAME"
