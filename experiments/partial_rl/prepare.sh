#!/bin/bash
# Same node image as experiments/full_rl, but no math judge is needed.
set -euo pipefail
cd "$(dirname "$0")/../.."
work=/tmp/rsi_partial
mkdir -p "$work"
if [[ ! -e "$work/env/bin/python" ]]; then
    /opt/conda/bin/python -m venv --system-site-packages "$work/env"
fi
"$work/env/bin/python" -m pip install transformers==4.52.4 'accelerate>=1.0' zstandard
"$work/env/bin/python" -m pip install --ignore-installed jinja2==3.1.6 markupsafe==3.0.2
if [[ ! -d "$work/model" ]]; then cp -r data/models/Qwen3-1.7B "$work/model"; fi
sed 's|data/models/Qwen3-1.7B/|model/|' experiments/tango/weights.sha256 | (cd "$work";sha256sum -c -)
touch "$work/verified"
if [[ ! -d "$work/jail" ]]; then
    dest="$work/jail/opt/conda/lib/python3.10"
    mkdir -p "$dest"
    tar -C /opt/conda/lib/python3.10 --exclude=site-packages --exclude=__pycache__ --exclude=test -cf - . | tar -C "$dest" -xf -
    chmod -R a-w "$work/jail"
fi
HSL="$work/hsl" bash experiments/hidden_rl/bootstrap_slime.sh
"$work/hsl/utils/bin/uv" pip install --python "$work/hsl/dry/bin/python" zstandard
