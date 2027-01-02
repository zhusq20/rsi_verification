#!/bin/bash
source "$(dirname "$0")/env.sh"
case "$1" in
  matched) export CUDA_VISIBLE_DEVICES=0,1,2,3; port=29731 ;;
  independent) export CUDA_VISIBLE_DEVICES=4,5,6,7; port=29735 ;;
  *) exit 2 ;;
esac
exec python -m torch.distributed.run --nproc_per_node=4 --master_addr=127.0.0.1 --master_port="$port" experiments/rule_pairs/train_rules.py "$1"
