#!/usr/bin/env bash
set -euo pipefail
source "$NEW/env.sh"
role=$1
name=$2
model=$3
dataset=$4
target=$STORAGE_PATH/models/$name
case "$role" in
    questioner) reward=caller_penalty; n=4; steps=5; save=1; gpus=0,1,2,3; ngpus=4; micro=2; exp=8;;
    solver) reward=math; n=5; steps=15; save=5; gpus=0,1,2,3,4,5,6,7; ngpus=8; micro=1; exp=1;;
    *) exit 2;;
esac
export RZERO_RAY_TEMP
RZERO_RAY_TEMP=$(mktemp -d /tmp/rz17-ray.XXXXXXXX)
export CUDA_VISIBLE_DEVICES="$gpus"
echo "$(date -u) START $name role=$role input=$model data=$dataset output=$target rays=$RZERO_RAY_TEMP judge=${RZERO_SOLVER:-none}"
test -s "$dataset"
args=()
if [[ -n "${RESUME_CKPT:-}" ]]; then
    args+=("trainer.load_checkpoint_path=$RESUME_CKPT")
else
    test ! -e "$target" || { echo "Output already exists: $target"; exit 1; }
fi
python -m verl.trainer.main config=examples/config.yaml \
    data.train_files="$dataset" data.val_files="$dataset" data.max_response_length=4096 \
    data.rollout_batch_size=512 data.format_prompt=./examples/format_prompt/"$role".jinja \
    algorithm.kl_coef=0.01 worker.actor.optim.lr=1e-6 worker.actor.optim.weight_decay=0.01 \
    worker.actor.model.model_path="$model" \
    worker.reward.reward_function=./examples/reward_function/"$reward".py:compute_score \
    worker.actor.global_batch_size=128 \
    worker.actor.micro_batch_size_per_device_for_update="$micro" \
    worker.actor.micro_batch_size_per_device_for_experience="$exp" \
    worker.rollout.n="$n" worker.rollout.temperature=1.0 worker.rollout.top_p=0.99 \
    trainer.n_gpus_per_node="$ngpus" 'trainer.logger=[console]' \
    trainer.val_before_train=false trainer.val_freq=-1 \
    trainer.experiment_name="$name" trainer.save_checkpoint_path="$target" \
    trainer.total_epochs=100 trainer.max_steps="$steps" trainer.save_freq="$save" \
    trainer.save_limit=2 "${args[@]}"
actor="$target/global_step_$steps/actor"
test -s "$actor/model_world_size_${ngpus}_rank_0.pt"
python scripts/model_merger.py --local_dir "$actor"
python "$NEW/compare.py" "$model" "$actor/huggingface" | tee "$ARCHIVE/logs/$name.weights.json"
echo "$(date -u) END $name"
