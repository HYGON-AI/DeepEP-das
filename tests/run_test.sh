#!/bin/bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

# rocSHMEM
export ROCSHMEM_GDA_NUM_QPS_DEFAULT_CTX=288
export ROCSHMEM_MAX_NUM_CONTEXTS=60
export ROCSHMEM_ALLOWED_IBV_DEVICES=mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9
export ROCSHMEM_HEAP_SIZE=3737418240
export ROCSHMEM_TOPO_FILE_FORCE=./topo.config

# export ROCSHMEM_IB_GID_INDEX=0      # ROCE
# export ROCSHMEM_GDR_DISABLE_XDP=1   # disable xdp
# export ROCSHMEM_DISABLE_HDP_FLUSH=1 # disable hdp flush

# common
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONPATH=$(pwd)/../

# test
# 用法:
#   2 个参数: <node-rank> <lowl|norm>   (nnodes 默认为 2)
#   3 个参数: <nnodes> <node-rank> <lowl|norm>
if [ "$#" -eq 3 ]; then
    NNODES=$1
    NODE_RANK=$2
    MODE=$3
elif [ "$#" -eq 2 ]; then
    NNODES=2
    NODE_RANK=$1
    MODE=$2
else
    echo "Usage: $0 [nnodes] <node-rank> <lowl|norm>"
    echo "  2 args: <node-rank> <lowl|norm>  (nnodes defaults to 2)"
    echo "  3 args: <nnodes> <node-rank> <lowl|norm>"
    exit 1
fi

if [ "$MODE" = "lowl" ]; then
    # 测试节点间低延迟
    torchrun --nproc-per-node=1 --nnodes=$NNODES --node-rank=$NODE_RANK --master-addr="127.0.0.1" --master-port=1234 ./test_low_latency.py
elif [ "$MODE" = "norm" ]; then
    # 测试节点间高吞吐
    torchrun --nproc-per-node=1 --nnodes=$NNODES --node-rank=$NODE_RANK --master-addr="127.0.0.1" --master-port=1234 ./test_internode.py
else
    echo "Error: MODE must be 'lowl' or 'norm' (got '$MODE')"
    echo "Usage: $0 [nnodes] <node-rank> <lowl|norm>"
    exit 1
fi
