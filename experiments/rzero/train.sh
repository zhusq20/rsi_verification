#!/usr/bin/env bash
set -euo pipefail
role=$1
model=$2
name=$3
dataset=$4
case "$role" in
    questioner) reward=caller_penalty; n=4 ;;
    solver) reward=math; n=5 ;;
    *) exit 2 ;;
esac
export RZERO_RAY_TEMP
RZERO_RAY_TEMP=$(mktemp -d /tmp/rzero-ray.XXXXXXXX)
target="$STORAGE_PATH/models/$name"
test ! -e "$target"
CUDA_VISIBLE_DEVICES="$RZERO_TRAIN_GPUS" python -m verl.trainer.main \
    config=examples/config.yaml \
    data.train_files="$dataset" data.val_files="$dataset" \
    data.max_response_length="$RZERO_MAX_TOKENS" \
    data.rollout_batch_size=4 data.val_batch_size=4 \
    data.format_prompt=./examples/format_prompt/"$role".jinja \
    worker.actor.model.model_path="$model" \
    worker.reward.reward_function=./examples/reward_function/"$reward".py:compute_score \
    worker.actor.global_batch_size=4 \
    worker.actor.micro_batch_size_per_device_for_update=1 \
    worker.actor.micro_batch_size_per_device_for_experience=1 \
    worker.rollout.n="$n" worker.rollout.gpu_memory_utilization=0.35 \
    worker.rollout.enforce_eager=true \
    trainer.n_gpus_per_node=2 'trainer.logger=[console]' \
    trainer.val_before_train=false trainer.val_freq=-1 \
    trainer.experiment_name="$name" trainer.save_checkpoint_path="$target" \
    trainer.total_epochs=2 trainer.max_steps=2 trainer.save_freq=2
python scripts/model_merger.py --local_dir "$target/global_step_2/actor"
python "$(dirname "$0")/compare.py" "$model" "$target/global_step_2/actor/huggingface" | tee "$STORAGE_PATH/logs/$name.weights.json"
