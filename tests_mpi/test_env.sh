#!/bin/bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

# DeepEP MPI test environment.
export PYTHONPATH=$(pwd)

# Keep multi-rank test output readable by default. Set DEEPEP_TEST_VERBOSE=1
# before running if full distributed/NCCL diagnostics are needed.
export TORCH_CPP_LOG_LEVEL=${TORCH_CPP_LOG_LEVEL:-ERROR}
export TORCH_DISTRIBUTED_DEBUG=${TORCH_DISTRIBUTED_DEBUG:-OFF}
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export RCCL_DEBUG=${RCCL_DEBUG:-${NCCL_DEBUG}}
export GLOG_minloglevel=${GLOG_minloglevel:-2}

# rocSHMEM
export ROCSHMEM_GDA_NUM_QPS_DEFAULT_CTX=${ROCSHMEM_GDA_NUM_QPS_DEFAULT_CTX:-288}

# SHCA environment.
if [[ -z "${ROCSHMEM_ALLOWED_IBV_DEVICES:-}" ]]; then
    if compgen -G '/sys/class/infiniband/shca_*' >/dev/null; then
        export ROCSHMEM_ALLOWED_IBV_DEVICES=shca_0,shca_1,shca_2,shca_3
    else
        export ROCSHMEM_ALLOWED_IBV_DEVICES=mlx5_0,mlx5_1,mlx5_2,mlx5_3
    fi
fi
export ROCSHMEM_HEAP_SIZE=${ROCSHMEM_HEAP_SIZE:-3737418240}
export ROCSHMEM_TOPO_FILE_FORCE=${ROCSHMEM_TOPO_FILE_FORCE:-$(pwd)/tests_mpi/topo.config}
# This test environment always supplies an explicit topology. Keep rocSHMEM's
# automatic OAM discovery from taking precedence over that deterministic map.
export ROCSHMEM_DISABLE_AUTOTOPO=${ROCSHMEM_DISABLE_AUTOTOPO:-1}

# Low-latency layered backends are opt-in. Canonical OPT wins if both public
# switches are enabled, so an ambiguous deployment fails closed.
export DEEPEP_ENABLE_LL_LAYERED_OPT=${DEEPEP_ENABLE_LL_LAYERED_OPT:-0}
export DEEPEP_ENABLE_LL_LAYERED_DEVELOP=${DEEPEP_ENABLE_LL_LAYERED_DEVELOP:-0}
export DEEPEP_TEST_PATTERN=${DEEPEP_TEST_PATTERN:-peer_r100}
export DEEPEP_TEST_LL_ROUTE_TELEMETRY=${DEEPEP_TEST_LL_ROUTE_TELEMETRY:-0}

export HSA_USE_SVM=0
export HSA_FORCE_FINE_GRAIN_PCIE=1

# NMZ options.
# export ROCSHMEM_DISABLE_HDP_FLUSH=1
# export ROCSHMEM_GDR_DISABLE_XDP=1

# duSHMEM
# export LD_LIBRARY_PATH=/opt/dtk/dushmem/lib:$LD_LIBRARY_PATH
# export DEEP_EP_DEVICE_TO_HCA_MAPPING=0:mlx5_2:1,1:mlx5_3:1,2:mlx5_4:1,3:mlx5_5:1,4:mlx5_6:1,5:mlx5_7:1,6:mlx5_8:1,7:mlx5_9:1
# export NVSHMEM_SYMMETRIC_SIZE=10737418240
