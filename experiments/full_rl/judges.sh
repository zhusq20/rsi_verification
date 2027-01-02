set -eu
source experiments/full_rl/env.sh
export LLAMA_SERVER="$PWD/runs/local_judge/llama-bin/llama-server"
export LD_LIBRARY_PATH="$(dirname "$LLAMA_SERVER"):$LD_LIBRARY_PATH"
judge="$WORK/Qwen3-4B-Q8_0.gguf"
alias_name=Qwen3-4B-Q8_0
echo "8c2f07f26af9747e41988551106f149b03eb9b5cb6df636027b6bf6278473300  $judge" | sha256sum -c -
for gpu in "$@"; do
 port=$((19840+gpu))
 if curl -sf "http://127.0.0.1:$port/health" >/dev/null; then
    curl -fsS "http://127.0.0.1:$port/v1/models" | python -c 'import json,sys; assert [x["id"] for x in json.load(sys.stdin)["data"]] == [sys.argv[1]]' "$alias_name"
    continue
 fi
 CUDA_VISIBLE_DEVICES=$gpu JUDGE_CONTEXT=4096 JUDGE_SLOTS=16 setsid bash experiments/tango/serve_local_judge.sh "$judge" "$port" "$alias_name" </dev/null > "$WORK/logs/judge$gpu" 2>&1 &
 echo $! > "$WORK/judge$gpu.pid"
done
