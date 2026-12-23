#!/usr/bin/env bash
# Run after prepare.sh with vLLM 0.9.1 installed.
set -euo pipefail
author=runs/tango/author
rev=411ed834e1c99a41b8165e588f446c423a35bfc3
if [[ ! -d "$author/.git" ]]; then
    git clone --no-checkout https://github.com/kaiwenzha/rl-tango.git "$author"
    git -C "$author" checkout --detach "$rev"
fi
[[ $(git -C "$author" rev-parse HEAD) == "$rev" ]]
(
    cd runs/tango
    mkdir -p datasets
    fetch_eurus_dataset() {
        local target="datasets/$3"
        if [[ ! -f "$target" ]]; then
            curl -fsSL --retry 3 "https://huggingface.co/datasets/PRIME-RL/$1/resolve/$2/$3" -o "$target.part"
            mv "$target.part" "$target"
        fi
    }
    fetch_eurus_dataset Eurus-2-RL-Data 9776b13264b5aaa0b16495fcf086a0a8d86fd655 train.parquet
    fetch_eurus_dataset Eurus-2-SFT-Data 5354c0a4cd0369ffd684f4b1892668c952baf5e8 0000.parquet
    sha256sum -c <<'END'
16feb28654b54924307ea0b5e866f65aca4980e3b3b891a8ab68ce52b5f460dd  datasets/train.parquet
bd9e17f93bc8b9a4389b803ec3f80ebdaf5f5d820af2574bbd75d6a6ec5bb9ef  datasets/0000.parquet
END
)
source experiments/tango/env.sh
python experiments/tango/paper_data.py
python experiments/tango/test_paper.py
