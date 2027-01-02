# Source in bash from the project root.
export REPLAY_TAG=history01 REPLAY_SEED=42
source experiments/signal_replay/env.sh
export HR="$PWD/experiments/history_repair"
export PYTHONPATH="$HR:$PYTHONPATH"
