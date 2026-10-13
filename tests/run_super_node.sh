#!/bin/bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

export NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME=em2
export GLOO_SOCKET_IFNAME=em2
export HIP_BUFFER_EXTRA_SIZE=0
export ROCSHMEM_GDR_DISABLE_XDP=1

# if use shca nic in super node, open below env.
# export ROCSHMEM_BACKEND=gda
# export ROCSHMEM_GDA_PROVIDER=shca
# unset ROCSHMEM_GDR_DISABLE_XDP
# export DEEPEP_ENABLE_LL_LAYERED_OPT=1

# common
# export HIP_VISIBLE_DEVICES=0,1,2,3
# export PYTHONPATH=$(pwd)/../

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
    export ROCSHMEM_IPC_MNVL=1
    torchrun --nproc-per-node=1 --nnodes=$NNODES --node-rank=$NODE_RANK --master-addr="127.0.0.1" --master-port=12345 ./test_low_latency.py --num-processes 4
elif [ "$MODE" = "norm" ]; then
    # 测试节点间高吞吐
    export DEEP_EP_NORMAL_MNVL=1
    torchrun --nproc-per-node=1 --nnodes=$NNODES --node-rank=$NODE_RANK --master-addr="127.0.0.1" --master-port=12345 ./test_intranode.py --num-processes 4
else
    echo "Error: MODE must be 'lowl' or 'norm' (got '$MODE')"
    echo "Usage: $0 [nnodes] <node-rank> <lowl|norm>"
    exit 1
fi

