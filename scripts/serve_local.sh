#!/usr/bin/env bash
# Starts one llama.cpp server per model. Install it first with: brew install llama.cpp
#
#   scripts/serve_local.sh            Qwen3.5 0.8B and 2B
#   scripts/serve_local.sh 0.8B 4B    pick sizes: 0.8B 2B 4B 9B
#
# Ctrl+C stops every server.
set -euo pipefail

command -v llama-server >/dev/null || {
  echo "llama-server not found. Install it with: brew install llama.cpp" >&2
  exit 1
}

slots="${SLOTS:-8}"
sizes=("$@")
[ ${#sizes[@]} -gt 0 ] || sizes=(0.8B 2B)

port_for() {
  case "$1" in
    0.8B) echo 8081 ;;
    2B) echo 8082 ;;
    4B) echo 8083 ;;
    9B) echo 8084 ;;
    *) echo "unknown size $1, expected 0.8B, 2B, 4B or 9B" >&2; return 1 ;;
  esac
}

trap 'kill 0' EXIT
for size in "${sizes[@]}"; do
  port="$(port_for "$size")"
  echo "Qwen3.5-$size on http://127.0.0.1:$port/v1"
  llama-server -hf "unsloth/Qwen3.5-$size-GGUF:Q8_0" --port "$port" \
    --parallel "$slots" --ctx-size $((slots * 4096)) --jinja \
    --no-mmproj --cache-ram 0 --log-disable &
done
wait
