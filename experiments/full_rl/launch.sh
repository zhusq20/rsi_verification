set -euo pipefail
source experiments/full_rl/env.sh
task=$1
seed=$2
arm=$3
case $4 in
 0) export CUDA_VISIBLE_DEVICES=0,1,2,3 ;;
 4) export CUDA_VISIBLE_DEVICES=4,5,6,7 ;;
 *) exit 2 ;;
esac
exec python -m torch.distributed.run --nproc_per_node=4 --master_addr=127.0.0.1 --master_port=$((29603+$4)) experiments/full_rl/train.py "$task" "$seed" "$arm"
