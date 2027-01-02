#!/usr/bin/env bash
set -euo pipefail
export BOUNDARY="${BOUNDARY:-$PWD/runs/full_rl/boundary-400}"
source "$(dirname "$0")/env.sh"
[[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>512{n++}END{print n+0}')" == 0 ]]
"$JUDGE_PY" - <<'PY'
import json,shutil
from pairs import ROOT,save,sha
old=ROOT.parent/'boundary-01'
plan=json.loads((old/'plan.json').read_text())
ROOT.mkdir(exist_ok=False)
for split,digest in plan['hashes'].items():
    file=ROOT/(split+'.json')
    shutil.copyfile(old/file.name,file)
    assert sha(file)==digest
plan.update(epochs=80,steps=400,parent=old.name,checkpoints=[30,60,100,200,400],trend="Paired change in preference effect from 30 to 400 on the same questions. Report every checkpoint per seed.")
save(ROOT/'plan.json',plan)
PY
for job in '42 regular 0,1 29610' '42 boundary 2,3 29611' '137 regular 4,5 29612' '137 boundary 6,7 29613'; do
    read -r seed arm cards port <<< "$job"
    log="$BOUNDARY/$seed-$arm.log"
    (set -C; : > "$log")
    CUDA_VISIBLE_DEVICES="$cards" nohup setsid "$SLIME_PY" -m torch.distributed.run --master_addr=127.0.0.1 --master_port="$port" --nproc_per_node=2 experiments/boundary_rl/extend.py "$seed" "$arm" >> "$log" 2>&1 </dev/null &
    echo "$!" > "$log.pid"
    echo "$seed $arm GPUs $cards PID $!"
done
