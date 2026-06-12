#!/bin/bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

extra_args=()
hidden=""
num_tokens=""
num_experts=""
num_topk=""

for para in "${@:3}"; do
    case "$para" in
        --launch_with_binding=*)
            launch_with_binding=${para#*=}
            ;;
        --testmode=*)
            testmode=${para#*=}
            ;;
        --profiling=*)
            profiling=${para#*=}
            ;;
        --hidden=*)
            hidden=${para#*=}
            ;;
        --num-tokens=*)
            num_tokens=${para#*=}
            ;;
        --num-experts=*)
            num_experts=${para#*=}
            ;;
        --num-topk=*)
            num_topk=${para#*=}
            ;;
        *)
            extra_args+=("$para")
            ;;
    esac
done

test_extra_args="${extra_args[*]}"

DIST_URL=${1}
DIST_PORT=${2}
RANK=$OMPI_COMM_WORLD_RANK
LOCAL_RANK=$OMPI_COMM_WORLD_LOCAL_RANK
WORLD_SIZE=$OMPI_COMM_WORLD_SIZE

DISTRIBUTED_ARGS=(
    --rank ${RANK}
    --world-size ${WORLD_SIZE}
    --local-rank ${LOCAL_RANK}
    --dist-url tcp://${DIST_URL}:${DIST_PORT}
)

hidden=${hidden:-7168}
num_experts=${num_experts:-256}
num_topk=${num_topk:-8}

case ${testmode} in
    intranode)
        num_tokens=${num_tokens:-4096}
        test_file="${TEST_DIR}/test_intranode.py"
        ;;
    lowlatency)
        num_tokens=${num_tokens:-128}
        test_file="${TEST_DIR}/test_low_latency.py"
        ;;
    internode|*)
        num_tokens=${num_tokens:-4096}
        test_file="${TEST_DIR}/test_internode.py"
        ;;
esac

TEST_BASE_ARGS=(
    --hidden ${hidden}
    --num-experts ${num_experts}
    --num-topk ${num_topk}
    --num-tokens ${num_tokens}
)

APP="python3 -u ${test_file} \
    ${DISTRIBUTED_ARGS[@]} \
    ${TEST_BASE_ARGS[@]} \
    ${test_extra_args}"

TORCH_PROFIE_ARGS=(
    --profile
    --profile-ranks 0 1 2 3 4 6 8 32
    --profile-step-start 3
    --profile-step-end 4
    --profile-dir torch_prof_aibenchmark_8nodes_tp4-pp2-ep8-etp2-cp1-vp2
    --use-pytorch-profiler
)

HIP_PROFIE_ARGS=(
    --profile
    --profile-ranks 0 1 2 3 4 6 8 32
    --profile-step-start 4
    --profile-step-end 5
    --use-hip-profiler
)

if [[ $profiling == "torch" ]]; then
    APP+=" ${TORCH_PROFIE_ARGS[*]}"
elif [[ $profiling == "hip" ]]; then
    mkdir -p hip_prof_data
    APP+=" ${HIP_PROFIE_ARGS[*]}"
    APP="hipprof -d hip_prof_data --hip-trace --trace-off ${APP}"
fi

if [ "$RANK" -eq 0 ]; then
    echo "=== DeepEP Test Start ==="
    echo "Test mode: ${testmode:-internode}"
    echo "World size: $WORLD_SIZE"
    echo "Master: $DIST_URL:$DIST_PORT"
    echo "PYTHONPATH: $PYTHONPATH"
    echo "TEST_DIR: $TEST_DIR"
    echo "Test file: ${test_file}"
    echo "Hidden: ${hidden}"
    echo "Num tokens: ${num_tokens}"
    echo "Num experts: ${num_experts}"
    echo "Num topk: ${num_topk}"
    echo "Extra args: ${test_extra_args:-none}"
    echo "Profiling: ${profiling:-none}"
    echo "ROCSHMEM_TOPO_FILE_FORCE: $ROCSHMEM_TOPO_FILE_FORCE"
    echo "NCCL_PLUGIN: ${NCCL_NET_PLUGIN:-none}"
    echo "NCCL_IB_HCA: ${NCCL_IB_HCA:-auto}"
    echo "HSA_FORCE_FINE_GRAIN_PCIE: ${HSA_FORCE_FINE_GRAIN_PCIE:-not set}"
fi

if [[ "${DEEPEP_TEST_VERBOSE:-0}" != "0" ]]; then
    echo "launch_with_binding=${launch_with_binding}, APP=${APP}"
elif [ "$RANK" -eq 0 ]; then
    echo "Launching ${testmode:-internode} test on ${WORLD_SIZE} ranks"
fi

if [[ -n "${launch_with_binding}" ]]; then
    exec "${launch_with_binding}" "${LOCAL_RANK}" ${APP}
else
    exec ${APP}
fi
