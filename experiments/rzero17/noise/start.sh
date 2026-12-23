#!/usr/bin/env bash
# Invoke in the R-Zero environment. Launch only in a fresh directory.
set -euo pipefail
NEW=$(cd "$(dirname "$0")/.." && pwd)
REPO=$(cd "$NEW/../.." && pwd)
VENV=$(python -c 'import sys; print(sys.prefix)')
RUN=$(realpath -m "${1:?new suite directory}")
mkdir "$RUN"
exec > "$RUN/driver.log" 2>&1
echo "$$" > "$RUN/driver.pid"
trap 'echo "$?" > "$RUN/driver.exit"' EXIT
TMPWORK=$(mktemp -d /tmp/rz-noise.XXXXXXXX)
SCRATCH=$(mktemp -d /dev/shm/rz-noise.XXXXXXXX)
FAST=$SCRATCH/current
ARCHIVE=$RUN/shared
export NEW REPO VENV RUN TMPWORK SCRATCH FAST ARCHIVE
for name in REPO VENV RUN TMPWORK SCRATCH FAST NEW ARCHIVE; do
    printf 'export %s=%q\n' "$name" "${!name}"
done > "$RUN/environment.sh"
mkdir -p "$ARCHIVE"/{logs,evaluation,models,generated_question,train_records,provenance}
mkdir -p "$SCRATCH/shared"/{models,logs,temp_results,generated_question,evaluation}
ln -s "$SCRATCH/shared" "$FAST"
echo "$(date -u) Preparing shared round 1 in $SCRATCH"
git clone --quiet --no-hardlinks --no-checkout "$REPO/data/upstream/R-Zero" "$TMPWORK/upstream"
cd "$TMPWORK/upstream"
git checkout --quiet --detach 5699329d018d79535b7910abdedf5a6eebf355fd
git apply "$NEW/local.patch"
cp -a "$REPO/data/models/Qwen3-1.7B-Base" "$FAST/"
cp "$NEW"/{weights.sha256,local.patch} "$ARCHIVE/provenance/"
source "$NEW/env.sh"
(cd "$BASE" && sha256sum -c "$NEW/weights.sha256")
cp "$REPO/data/rzero-math7/manifest.json" "$ARCHIVE/provenance/math7.json"
(cd "$REPO/data/rzero-math7" && python -c 'import hashlib,json,pathlib; f=pathlib.Path("test.json"); assert hashlib.sha256(f.read_bytes()).hexdigest()==json.load(open("manifest.json"))[f.name]')
CUDA_VISIBLE_DEVICES=0 python "$NEW/preflight.py" | tee "$ARCHIVE/logs/preflight.log"
python "$NEW/check_grading.py" | tee "$ARCHIVE/logs/check_grading.log"
python "$NEW/noise/shared.py"
python "$NEW/noise/suite.py"
