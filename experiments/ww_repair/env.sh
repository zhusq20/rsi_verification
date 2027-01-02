set -euo pipefail
case "$1" in 142|242) export REPLAY_SEED=$1 ;; *) exit 2 ;; esac
export REPLAY_TAG=ww01
source experiments/signal_replay/env.sh
export WW_DIR="$PWD/experiments/ww_repair"
export HR="$PWD/experiments/history_repair"
export PYTHONPATH="$WW_DIR:$PWD/experiments/repair_replication:$HR:$PYTHONPATH"
