set -euo pipefail
case "$1" in 142|242) export REPLAY_SEED=$1 ;; *) exit 2 ;; esac
export REPLAY_TAG=repair02
source experiments/signal_replay/env.sh
export REP="$PWD/experiments/repair_replication"
export HR="$PWD/experiments/history_repair"
export PYTHONPATH="$REP:$HR:$PYTHONPATH"
