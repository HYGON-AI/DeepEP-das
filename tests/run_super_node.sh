#!/bin/bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

export NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-em2}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-em2}
export HIP_BUFFER_EXTRA_SIZE=0

# common
# export HIP_VISIBLE_DEVICES=0,1,2,3
# export PYTHONPATH=$(pwd)/../

# test
# 用法:
#   2 个参数: <node-rank> <lowl|norm|lowl_multi>   (nnodes 默认为 2)
#   3 个参数: <nnodes> <node-rank> <lowl|norm|lowl_multi>
#
# lowl_multi: 多超节点低延迟, 超节点内走 fabric (ROCSHMEM_IPC_MNVL), 超节点间走 shca 网卡 RDMA (GDA)
#   可选环境变量:
#     MNVL_NPES   每个超节点的卡数, 只能是 4/16/32 (默认 32); EP 总卡数必须是它的整数倍
#     NUM_EXPERTS 专家数 (默认 256), 必须能被 EP 总卡数整除
#   node-rank 必须按超节点连续编号 (超节点 A 的节点在前, 超节点 B 的节点在后)
#   例: 2 个 32 卡超节点 (16 台 4 卡机器, EP64): bash run_super_node.sh 16 <0..15> lowl_multi
#       用 2 台机器模拟 2 个超节点 (EP8):          MNVL_NPES=4 bash run_super_node.sh 2 <0|1> lowl_multi
if [ "$#" -eq 3 ]; then
    NNODES=$1
    NODE_RANK=$2
    MODE=$3
elif [ "$#" -eq 2 ]; then
    NNODES=2
    NODE_RANK=$1
    MODE=$2
else
    echo "Usage: $0 [nnodes] <node-rank> <lowl|norm|lowl_multi>"
    echo "  2 args: <node-rank> <lowl|norm|lowl_multi>  (nnodes defaults to 2)"
    echo "  3 args: <nnodes> <node-rank> <lowl|norm|lowl_multi>"
    exit 1
fi

MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-12345}

if [ "$MODE" = "lowl" ]; then
    # 测试节点间低延迟
    export ROCSHMEM_IPC_MNVL=1
    torchrun --nproc-per-node=1 --nnodes=$NNODES --node-rank=$NODE_RANK --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" ./test_low_latency.py --num-processes 4
elif [ "$MODE" = "lowl_multi" ]; then
    # 测试多超节点低延迟: 超节点内 fabric P2P, 超节点间 shca RDMA
    MNVL_NPES=${MNVL_NPES:-32}
    NUM_EXPERTS=${NUM_EXPERTS:-256}
    NUM_RANKS=$((NNODES * 4))
    # ranks <= MNVL_NPES: single super node (ipc); otherwise multiple super nodes (gda), must be a multiple
    if { [ $NUM_RANKS -gt $MNVL_NPES ] && [ $((NUM_RANKS % MNVL_NPES)) -ne 0 ]; } || [ $((NUM_EXPERTS % NUM_RANKS)) -ne 0 ]; then
        echo "Error: ranks ($NUM_RANKS) must be <= or a multiple of MNVL_NPES ($MNVL_NPES)," \
             "and NUM_EXPERTS ($NUM_EXPERTS) must be a multiple of ranks"
        exit 1
    fi
    export ROCSHMEM_IPC_MNVL=1
    export ROCSHMEM_IPC_MNVL_NPES=$MNVL_NPES
    export ROCSHMEM_BACKEND=gda
    export ROCSHMEM_GDA_PROVIDER=shca
    export DEEPEP_ENABLE_LL_LAYERED_OPT=1
    unset DEEPEP_ENABLE_LL_LAYERED_DEVELOP
    if [ "$NUM_RANKS" -le "$MNVL_NPES" ]; then
        unset DEEPEP_ENABLE_LL_LAYERED_OPT
    fi
    echo "lowl_multi: ranks=$NUM_RANKS, super node size=$MNVL_NPES, experts=$NUM_EXPERTS"
    torchrun --nproc-per-node=1 --nnodes=$NNODES --node-rank=$NODE_RANK --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" ./test_low_latency.py --num-processes 4 --num-experts $NUM_EXPERTS
elif [ "$MODE" = "norm" ]; then
    # 测试节点间高吞吐
    export DEEP_EP_NORMAL_MNVL=1
    NUM_RANKS=$((NNODES * 4))
    if [ "$NUM_RANKS" -eq 40 ]; then
        NUM_EXPERTS=${NUM_EXPERTS:-320}
    else
        NUM_EXPERTS=${NUM_EXPERTS:-256}
    fi
    if [ $((NUM_EXPERTS % NUM_RANKS)) -ne 0 ]; then
        echo "Error: NUM_EXPERTS ($NUM_EXPERTS) must be a multiple of ranks ($NUM_RANKS)"
        exit 1
    fi
    torchrun --nproc-per-node=1 --nnodes=$NNODES --node-rank=$NODE_RANK --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" ./test_intranode.py --num-processes 4 --num-experts "$NUM_EXPERTS"
else
    echo "Error: MODE must be 'lowl', 'norm' or 'lowl_multi' (got '$MODE')"
    echo "Usage: $0 [nnodes] <node-rank> <lowl|norm|lowl_multi>"
    exit 1
fi

