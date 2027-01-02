set -eu
source experiments/full_rl/env.sh
for rank in "$@"; do
 RANK=$rank CUDA_VISIBLE_DEVICES=$rank setsid python experiments/full_rl/rollout.py </dev/null > "$OUT/pilot-$rank.log" 2>&1 &
 echo $! > "$WORK/pilot-$rank.pid"
done
