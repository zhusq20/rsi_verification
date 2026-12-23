#!/usr/bin/env bash
# Usage: CUDA_VISIBLE_DEVICES=7 bash serve_local_judge.sh /path/to/model.gguf [port] [alias]
set -euo pipefail
model=${1:?Pass a local GGUF file}
port=${2:-18647}
alias_name=${3:-rsi-judge}
context=${JUDGE_CONTEXT:-2048}
slots=${JUDGE_SLOTS:-16}
: "${CUDA_VISIBLE_DEVICES:?Choose one available GPU}"
[[ -f "$model" ]] || { echo "Missing $model" >&2; exit 1; }
extra=()
if [[ "${model##*/}" == *Inkling-2-Mini* ]]; then
    extra+=(--chat-template-kwargs '{"reasoning_effort":"none"}')
fi
exec "${LLAMA_SERVER:-llama-server}" --host 127.0.0.1 --port "$port" \
    --model "$model" --alias "$alias_name" --jinja --reasoning off \
    --no-webui --no-cache-prompt --cache-ram 0 \
    -ngl 99 -np "$slots" -c "$((slots * context))" -b 4096 -ub 1024 -fa on -t 4 "${extra[@]}"
