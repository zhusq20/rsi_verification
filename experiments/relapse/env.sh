export REPLAY_TAG=relapse01 REPLAY_SEED=42
source experiments/signal_replay/env.sh
export RX="$PWD/experiments/relapse"
export HR="$PWD/experiments/history_repair"
export PYTHONPATH="$RX:$PYTHONPATH"
