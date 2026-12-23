#!/usr/bin/env bash
# Use only if the stopped R-Zero suite is requested again on the same host.
set -euo pipefail
run=$(realpath "${1:?pass the stopped R-Zero run directory}")
source "$run/environment.sh"
[[ "$run" == "$RUN" && "$FAST" -ef "$SCRATCH/shared" ]]
source "$NEW/env.sh"
exec 9>"$RUN/resume.lock"
flock -n 9
PYTHONPATH="$NEW:$PYTHONPATH" python - <<'PY'
import json
import pipeline as p
if json.loads((p.ARC/'status.json').read_text())['stage'] != 'stopped_after_candidates':
    raise RuntimeError('Only a clean stop before voting can be resumed')
q1 = p.FAST/'models/q1/global_step_5/actor/huggingface'
for path in [q1/'model.safetensors', p.FAST/'prompts.parquet', p.BASE/'config.json']:
    if not path.is_file():
        raise FileNotFoundError(path)
for i in range(8):
    name = f'generated_question/pool1_{i}.json'
    data = (p.FAST/name).read_bytes()
    if data != (p.ARC/name).read_bytes() or len(json.loads(data)) != 1000:
        raise RuntimeError(f'Mismatched shard {name}')
p.make_pool(1, q1, p.BASE)
p.status("shared_ready")
PY
python "$NEW/noise/suite.py"
