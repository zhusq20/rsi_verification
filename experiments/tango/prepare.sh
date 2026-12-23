#!/usr/bin/env bash
# Run from rsi_verification before sourcing env.sh.
set -euo pipefail
slime="${SLIME_N_ROOT:-$PWD/runs/tango/slime-n}"
rev=42869181ccce4abb706d9491c6d7ce302d0ea934
mkdir -p runs/tango/datasets
if [[ ! -d "$slime/.git" ]]; then
    git clone --no-checkout https://github.com/slime-n/slime-n.git "$slime"
    git -C "$slime" checkout --detach "$rev"
fi
[[ $(git -C "$slime" rev-parse HEAD) == "$rev" ]]
data=https://raw.githubusercontent.com/ZJU-REAL/CoVerRL/7cd9822503c684a7539328918bee22f7b59efafb/recipe/cover_rl/data
for path in MATH-7500/math7500_train.parquet MATH-TTT/test.parquet; do
    target=runs/tango/datasets/${path##*/}
    if [[ ! -f "$target" ]]; then
        curl --retry 3 -fsSL "$data/$path" -o "$target.part"
        mv "$target.part" "$target"
    fi
done
sha256sum --check <<'HASHES'
81df2d58fce0a4bd16dbf03ab4e3d57251ad52cf13a36199807ba66134a2da75  runs/tango/datasets/math7500_train.parquet
21983bb6770599b2fc3a67b532e27fa1e1b1dde43436ad21ee49c9cf0a67d3ba  runs/tango/datasets/test.parquet
HASHES
if [[ ! -s data/models/Qwen3-1.7B/model-00002-of-00002.safetensors ]]; then
    python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3-1.7B", revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
                  local_dir="data/models/Qwen3-1.7B")
PY
fi
sha256sum --check experiments/tango/weights.sha256
