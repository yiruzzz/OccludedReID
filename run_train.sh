#!/bin/bash
# run_clipreid.sh
# 同时运行前两个任务，等它们结束后再运行后两个
export CUDA_VISIBLE_DEVICES=0
# 同时运行 market 和 duke
nohup python train_clipreid.py --config_file configs/market.yml > market.log 2>&1 &
nohup python train_clipreid.py --config_file configs/duke.yml > duke.log 2>&1 &

# 等待这两个任务都结束
wait

# 顺序运行 occ_duke 和 msmt17
nohup python train_clipreid.py --config_file configs/occ_duke.yml > occ_duke.log 2>&1 &
nohup python train_clipreid.py --config_file configs/msmt17.yml > msmt17.log 2>&1 &
wait