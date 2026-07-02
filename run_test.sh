#!/usr/bin/env bash

# Default values
testmode="internode"
profiling=""
extra_args=()

for para in "$@"; do
    case "$para" in
        --testmode=*)
            testmode=${para#*=}
            ;;
        --profiling=*)
            profiling=${para#*=}
            ;;
        *)
            extra_args+=("$para")
            ;;
    esac
done

test_extra_args="${extra_args[*]}"

CURRENT_DIR=$(cd "$(dirname "$0")" && pwd)
echo "CURRENT_DIR = ${CURRENT_DIR}"
TEST_DIR=${CURRENT_DIR}/tests_mpi

DTK_ENV="/opt/dtk/env.sh"
TEST_ENV=${TEST_DIR}/test_env.sh

HOSTFILE="${TEST_DIR}/hostfile"
GPUS=$(($(cat "${HOSTFILE}" | sort | uniq | wc -l) * 8))
HOST="$(sed -n "1p" "${HOSTFILE}" | awk -F ' ' '{print $1}')"
PORT="${PORT:-1234}"
echo "HOST=${HOST}, PORT=${PORT}, GPUS=${GPUS}"

source "${TEST_ENV}"
export PYTHONPATH="${CURRENT_DIR}:${PYTHONPATH:-}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-^lo,docker0}"
export NCCL_NET_PLUGIN="${NCCL_NET_PLUGIN:-shca}"
export RCCL_NET_PLUGIN="${RCCL_NET_PLUGIN:-shca}"

mpirun -np "${GPUS}" --hostfile "${HOSTFILE}" \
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
    -x ROCSHMEM_MAX_NUM_CONTEXTS \
    -x DEEPEP_ENABLE_LL_LAYERED_OPT \
    bash -c "
        source ${DTK_ENV} && \
        source ${TEST_ENV} && \
        export TEST_DIR=${TEST_DIR} && \
        ${TEST_DIR}/test_start.sh \
        ${HOST} \
        ${PORT} \
        --testmode=${testmode} \
        --profiling=${profiling} \
        ${test_extra_args}
    "
wait

# Modify hostfile to select the test mode:
# ./run_test.sh --testmode=intranode
# ./run_test.sh --testmode=internode
# ./run_test.sh --testmode=lowlatency

# If scripts have CRLF line endings:
# sed -i 's/\r$//' build.sh run_test.sh tests_mpi/*.sh tests_mpi/hostfile
