# Run inside rsi_verification on this host image. Does not launch any training jobs.
set -euo pipefail
work=/tmp/rsifull
mkdir -p "$work/data/models" "$work/logs" runs/full_rl/qwen3-400
if [[ ! -e "$work/env/bin/python" ]]; then
  /opt/conda/bin/python -m venv --system-site-packages "$work/env"
  "$work/env/bin/python" -m pip install transformers==4.52.4 math-verify==0.7.0 huggingface-hub==0.36.2
  "$work/env/bin/python" -m pip install --ignore-installed jinja2==3.1.6 markupsafe==3.0.2
fi
if [[ ! -d "$work/data/models/Qwen3-1.7B" ]]; then cp -r data/models/Qwen3-1.7B "$work/data/models/"; fi
manifest="$PWD/experiments/tango/weights.sha256"
(cd "$work" && sha256sum -c "$manifest")
judge=Qwen3-4B-Q8_0.gguf
if [[ ! -e "$work/$judge" ]]; then cp "data/models/local_judge/$judge" "$work/"; fi
digest=8c2f07f26af9747e41988551106f149b03eb9b5cb6df636027b6bf6278473300
echo "$digest  $work/$judge" |sha256sum -c -
if [[ ! -d "$work/jail" ]]; then
  dest="$work/jail/opt/conda/lib/python3.10"
  mkdir -p "$dest"
  tar -C /opt/conda/lib/python3.10 --exclude=site-packages --exclude=__pycache__ --exclude=test -cf - . | tar -C "$dest" -xf -
  chmod -R a-w "$work/jail"
fi
