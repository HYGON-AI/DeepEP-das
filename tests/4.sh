#!/bin/bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

# rocSHMEM
export ROCSHMEM_GDA_NUM_QPS_DEFAULT_CTX=288
export ROCSHMEM_MAX_NUM_CONTEXTS=60
export ROCSHMEM_ALLOWED_IBV_DEVICES=shca_0,shca_1,shca_2,shca_3
export ROCSHMEM_HEAP_SIZE=3737418240
export ROCSHMEM_TOPO_FILE_FORCE=./topo1.config
#export ROCSHMEM_TOPO_FILE_FORCE=./topo2.config
#export DEEPEP_ENABLE_LL_LAYERED_OPT=1
#export DEEPEP_ENABLE_LL_LAYERED=1
# NMZ使用
# export ROCSHMEM_DISABLE_HDP_FLUSH=1
# export ROCSHMEM_GDR_DISABLE_XDP=1

# common
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONPATH=$(pwd)/../

# test
#torchrun --nproc-per-node=1 --nnodes=2 --node-rank=1 --master-addr="127.0.0.1" --master-port=1234 ./test_internode.py
#
#export ROCSHMEM_TOPO_FILE_FORCE=./topo2.config
#torchrun --nproc-per-node=1 --nnodes=2 --node-rank=1 --master-addr="127.0.0.1" --master-port=1234 ./test_low_latency.py # --pressure-test
#
#export ROCSHMEM_TOPO_FILE_FORCE=./topo1.config
#export DEEPEP_ENABLE_LL_LAYERED_OPT=1
#torchrun --nproc-per-node=1 --nnodes=2 --node-rank=1 --master-addr="127.0.0.1" --master-port=1234 ./test_low_latency.py # --pressure-test

unset DEEPEP_ENABLE_LL_LAYERED_OPT
export DEEPEP_ENABLE_MORI_EP_LL_LAYERED=1
torchrun --nproc-per-node=1 --nnodes=2 --node-rank=1 --master-addr="127.0.0.1" --master-port=1234 ./test_low_latency.py --quant-type 0
torchrun --nproc-per-node=1 --nnodes=2 --node-rank=1 --master-addr="127.0.0.1" --master-port=1234 ./test_low_latency.py --quant-type 1
