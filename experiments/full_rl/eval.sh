set -euo pipefail
source experiments/full_rl/env.sh
pids=()
for rank in 0 1 2 3; do
 CUDA_VISIBLE_DEVICES=$(($5+rank)) python experiments/full_rl/evaluate.py "$1" "$2" "$3" "$4" "$rank" &
 pids+=($!)
done
ok=1
for p in "${pids[@]}"; do wait "$p" || ok=0; done
test "$ok" = 1
python - "$@" <<'PY'
import sys,json,os,collections
from pathlib import Path
task,seed,arm,step=sys.argv[1:5]
root=Path(os.environ['OUT'])
f=root/task/f'seed-{seed}'/arm/f'eval-{step}'
c=collections.Counter()
for i in range(4):c.update(json.loads((f/f'rank-{i}.json').read_text()))
assert c['n']==len((root/f'{task}_eval.jsonl').read_text().splitlines())
for name in ('strict','extra','invalid'):
    c[name+'_rate']=c[name]/c['n']
print(c)
(f/'complete.json').write_text(json.dumps(c,indent=2))
PY
