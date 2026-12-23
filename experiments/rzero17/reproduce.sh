#!/usr/bin/env bash
# Run from a prepared R-Zero Python environment, on eight free GPUs.
set -euo pipefail
NEW=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$NEW/../.." && pwd)
VENV=$(python -c 'import sys;print(sys.prefix)')
ARCHIVE=$(realpath -m "${1:?provide a fresh archive directory}")
TMPWORK=$(mktemp -d /tmp/rz17b.XXXXXXXX)
FAST=$(mktemp -d /dev/shm/rz17b.XXXXXXXX)
export NEW REPO VENV ARCHIVE TMPWORK FAST
mkdir "$ARCHIVE"
mkdir -p "$ARCHIVE"/{logs,evaluation,models,generated_question,train_records,provenance}
mkdir -p "$FAST"/{models,logs,temp_results,generated_question,evaluation}
for name in REPO VENV FAST TMPWORK NEW ARCHIVE; do
    printf 'export %s=%q\n' "$name" "${!name}"
done > "$ARCHIVE/provenance/environment.sh"
echo "Local run in $TMPWORK and $FAST, archive in $ARCHIVE"
git clone --quiet --no-hardlinks --no-checkout "$REPO/data/upstream/R-Zero" "$TMPWORK/upstream"
cd "$TMPWORK/upstream"
git checkout --quiet --detach 5699329d018d79535b7910abdedf5a6eebf355fd
git apply "$NEW/local.patch"
cp -a "$REPO/data/models/Qwen3-1.7B-Base" "$FAST/"
cp "$NEW"/{weights.sha256,local.patch} "$ARCHIVE/provenance/"
source "$NEW/env.sh"
(cd "$BASE" && sha256sum -c "$NEW/weights.sha256")
python "$NEW/benchmarks.py" | tee "$ARCHIVE/logs/benchmarks.log"
cp "$REPO/data/rzero-math7/manifest.json" "$ARCHIVE/provenance/math7.json"
CUDA_VISIBLE_DEVICES=0 python "$NEW/preflight.py" | tee "$ARCHIVE/logs/preflight.log"
python "$NEW/check_grading.py" | tee "$ARCHIVE/logs/check_grading.log"
python "$NEW/pipeline.py" | tee "$ARCHIVE/logs/pipeline.log"
python "$NEW/summary.py" "$ARCHIVE" | tee "$ARCHIVE/logs/summary.log"
python "$NEW/audit.py" "$ARCHIVE" | tee "$ARCHIVE/logs/audit.log"
python "$NEW/format_check.py" "$ARCHIVE" | tee "$ARCHIVE/logs/format_check.log"
