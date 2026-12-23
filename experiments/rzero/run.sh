#!/usr/bin/env bash
# Run only the offline adapter. The unmodified author's launcher has external side effects.
set -euo pipefail
mode=${1:?Use check, sample, or smoke}
case "$mode" in
    check|sample|smoke) ;;
    *) echo "Use check, sample, or smoke." >&2; exit 2 ;;
esac
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
src="$root/data/upstream/R-Zero"
revision=5699329d018d79535b7910abdedf5a6eebf355fd
export BASE
BASE=$(realpath "${RZERO_BASE:-$root/data/models/Qwen3-4B-Base}")
test -s "$BASE/model.safetensors.index.json"
export STORAGE_PATH
STORAGE_PATH=$(realpath -m "${2:?Pass a new output directory on local storage}")
mkdir "$STORAGE_PATH"
mkdir "$STORAGE_PATH"/{generated_question,models,temp_results,logs}
echo "Output in $STORAGE_PATH"
git clone --quiet --no-hardlinks --no-checkout "$src" "$STORAGE_PATH/upstream"
cd "$STORAGE_PATH/upstream"
git checkout --quiet --detach "$revision"
git apply --check "$here/local.patch"
git apply "$here/local.patch"
git rev-parse HEAD > "$STORAGE_PATH/revision.txt"
sha256sum "$here/local.patch" > "$STORAGE_PATH/patch.sha256"

export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export WANDB_MODE=disabled RAY_USAGE_STATS_ENABLED=0 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_USE_V1=0 VLLM_DISABLE_COMPILE_CACHE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export NO_PROXY="localhost,127.0.0.1,$(hostname -i | cut -d' ' -f1)"
export no_proxy=$NO_PROXY
IFS=, read -r -a gpus <<< "${CUDA_VISIBLE_DEVICES:-0,1,2}"
export RZERO_JUDGE_GPU="${gpus[0]}"
if [[ "$mode" == smoke ]]; then
    if (( ${#gpus[@]} != 3 )); then
        echo "Set CUDA_VISIBLE_DEVICES to exactly three GPU IDs." >&2
        exit 2
    fi
    export RZERO_TRAIN_GPUS="${gpus[0]},${gpus[1]}" RZERO_JUDGE_GPU="${gpus[2]}"
fi
python "$here/check.py" | tee "$STORAGE_PATH/logs/check.log"
python "$here/replay.py" | tee "$STORAGE_PATH/logs/replay.json"
case "$mode" in
    sample)
        export RZERO_MAX_TOKENS=4096
        bash "$here/pool.sh" "$BASE" "$BASE" initial 48 > "$STORAGE_PATH/logs/initial.log" 2>&1
        cat "$STORAGE_PATH/logs/initial.selection.json"
        ;;
    smoke)
        export RZERO_MAX_TOKENS=1024
        export RZERO_MATH_CSV="$root/data/math_500_test.csv"
        test -s "$RZERO_MATH_CSV"
        python "$here/reference_check.py" | tee "$STORAGE_PATH/logs/reference.json"
        bash "$here/evaluate.sh" "$BASE" base
        bash "$here/rounds.sh"
        python "$here/summarize.py" "$STORAGE_PATH/evaluation" | tee "$STORAGE_PATH/logs/math.json"
        ;;
esac
