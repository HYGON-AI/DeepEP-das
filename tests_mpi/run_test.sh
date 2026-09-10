#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

set -uo pipefail

# Default values
testmode="internode"
profiling=""
extra_args=()
hostfile=""

for para in "$@"; do
    case "$para" in
        --testmode=*)
            testmode=${para#*=}
            ;;
        --profiling=*)
            profiling=${para#*=}
            ;;
        --hostfile=*)
            hostfile=${para#*=}
            ;;
        *)
            extra_args+=("$para")
            ;;
    esac
done

test_extra_args="${extra_args[*]}"

TEST_DIR=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "${TEST_DIR}/.." && pwd)
echo "TEST_DIR = ${TEST_DIR}"
echo "ROOT = ${ROOT}"

DTK_ENV="/opt/dtk/env.sh"
TEST_ENV=${TEST_DIR}/test_env.sh

HOSTFILE=${hostfile:-"${TEST_DIR}/hostfile"}
GPUS=$(($(cat "${HOSTFILE}" | sort | uniq | wc -l) * 8))
HOST="$(sed -n "1p" "${HOSTFILE}" | awk -F ' ' '{print $1}')"
PORT="${PORT:-1234}"
echo "HOST=${HOST}, PORT=${PORT}, GPUS=${GPUS}"

source "${TEST_ENV}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-^lo,docker0}"
export NCCL_NET_PLUGIN="${NCCL_NET_PLUGIN:-shca}"
export RCCL_NET_PLUGIN="${RCCL_NET_PLUGIN:-shca}"

optional_exports=()
for name in \
    DEEPEP_TEST_ALLOW_FORCE_ROUTE_MODE \
    DEEPEP_TEST_FORCE_ROUTE_MODE \
    DEEPEP_CALIBRATION_DIR \
    DEEPEP_CALIBRATION_FORCE; do
    if [[ -v ${name} ]]; then
        optional_exports+=(-x "${name}")
    fi
done

mpi_rc=0
mpirun -np "${GPUS}" --hostfile "${HOSTFILE}" --wdir "${ROOT}" \
    --allow-run-as-root \
    -x PYTHONPATH \
    -x LD_LIBRARY_PATH \
    -x NCCL_SOCKET_IFNAME \
    -x NCCL_NET_PLUGIN \
    -x RCCL_NET_PLUGIN \
    -x NCCL_DEBUG \
    -x RCCL_DEBUG \
    -x HIP_VISIBLE_DEVICES \
    -x HSA_FORCE_FINE_GRAIN_PCIE \
    -x HSA_USE_SVM \
    -x ROCSHMEM_ALLOWED_IBV_DEVICES \
    -x ROCSHMEM_TOPO_FILE_FORCE \
    -x ROCSHMEM_HEAP_SIZE \
    -x ROCSHMEM_GDA_NUM_QPS_DEFAULT_CTX \
    -x DEEPEP_ENABLE_LL_LAYERED_OPT \
    -x DEEPEP_ENABLE_LL_LAYERED_DEVELOP \
    -x DEEPEP_ENABLE_LL_LAYERED_DEVELOP_OPTIM \
    -x DEEPEP_TEST_PATTERN \
    -x DEEPEP_TEST_LL_ROUTE_TELEMETRY \
    "${optional_exports[@]}" \
    bash -c "
        cd ${ROOT} && \
        source ${DTK_ENV} && \
        source ${TEST_ENV} && \
        export TEST_DIR=${TEST_DIR} && \
        ${TEST_DIR}/test_start.sh \
        ${HOST} \
        ${PORT} \
        --testmode=${testmode} \
        --profiling=${profiling} \
        ${test_extra_args}
    " || mpi_rc=$?
wait
exit "${mpi_rc}"

# Modify hostfile to select the test mode:
# ./tests_mpi/run_test.sh --testmode=intranode
# ./tests_mpi/run_test.sh --testmode=internode
# ./tests_mpi/run_test.sh --testmode=lowlatency

# If scripts have CRLF line endings:
# sed -i 's/\r$//' build.sh run_test.sh tests_mpi/*.sh tests_mpi/hostfile
