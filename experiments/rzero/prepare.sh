#!/usr/bin/env bash
# Create a separate Python 3.10 environment for the paper's CUDA 12 stack.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
src="$root/data/upstream/R-Zero"
revision=5699329d018d79535b7910abdedf5a6eebf355fd
model_revision=906bfd4b4dc7f14ee4320094d8b41684abff8539
envdir=$(realpath -m "${1:?Pass a new directory for the Python 3.10 environment}")
mkdir -p "$root/data/upstream" "$root/data/models"
if [[ ! -d "$src" ]]; then
    git clone --no-checkout https://github.com/Chengsong-Huang/R-Zero.git "$src"
    git -C "$src" checkout --detach "$revision"
fi
test "$(git -C "$src" rev-parse HEAD)" = "$revision"
git -C "$src" apply --check "$here/local.patch"
if [[ -e "$envdir" ]]; then
    echo "Choose a new virtual environment directory." >&2
    exit 1
fi
python3.10 -m venv "$envdir"
"$envdir/bin/python" -m pip install uv==0.13.15
# The upstream PyAV pin needs system FFmpeg headers on this host. Use a binary wheel.
grep -Ev '^(av|flash_attn)==' "$src/requirements.txt" > "$envdir/requirements-rzero.txt"
printf '\nstopit==1.1.2\nsetuptools==78.1.1\nav==17.1.0\n' >> "$envdir/requirements-rzero.txt"
wheel='flash_attn-2.7.4.post1+cu12torch2.7cxx11abiTRUE-cp310-cp310-linux_x86_64.whl'
curl -fLsS --retry 2 -o "$envdir/$wheel" "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/$wheel"
(cd "$envdir" && echo "2d1819070504b6f9d8f117c453815835c6730a90b01aa25dca13f6d2b53c3f1e  $wheel" | sha256sum -c)
"$envdir/bin/uv" pip install --python "$envdir/bin/python" -r "$envdir/requirements-rzero.txt" "$envdir/$wheel"
"$envdir/bin/uv" pip check --python "$envdir/bin/python"
base="$root/data/models/Qwen3-4B-Base"
if [[ ! -d "$base" ]]; then
    "$envdir/bin/huggingface-cli" download Qwen/Qwen3-4B-Base --revision "$model_revision" --local-dir "$base"
fi
(cd "$base" && sha256sum -c "$here/weights.sha256")
csv="$root/data/math_500_test.csv"
if [[ ! -f "$csv" ]]; then
    curl -fsSL --retry 2 -o "$csv" https://openaipublic.blob.core.windows.net/simple-evals/math_500_test.csv
fi
echo "830003254c2894832217e1da6ed7fd9304546d2161640c1ce05ab9cccf532e2f  $csv" | sha256sum -c
echo "Activate with source $envdir/bin/activate"
