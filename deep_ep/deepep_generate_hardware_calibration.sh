#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: bash $0 <hostfile>" >&2
    exit 2
fi

HOSTFILE=$(realpath "$1")
if [[ ! -r "$HOSTFILE" ]]; then
    echo "Hostfile is not readable: $HOSTFILE" >&2
    exit 2
fi

DTK_ENV=${DTK_ENV:-/opt/dtk/env.sh}
if [[ -r "$DTK_ENV" ]]; then
    # shellcheck disable=SC1090
    source "$DTK_ENV"
fi

MASTER_HOST=$(awk 'NF && $1 !~ /^#/ {print $1; exit}' "$HOSTFILE")
MASTER_ADDR=${MASTER_HOST#*@}
WORLD_SIZE=$(
    awk '
        NF && $1 !~ /^#/ {
            slots = 1
            for (i = 2; i <= NF; ++i) {
                if ($i ~ /^slots=/) {
                    split($i, value, "=")
                    slots = value[2]
                }
            }
            total += slots
        }
        END {print total + 0}
    ' "$HOSTFILE"
)

if [[ -z "$MASTER_ADDR" || "$WORLD_SIZE" -le 0 ]]; then
    echo "Hostfile must contain hosts and optional slots=N fields" >&2
    exit 2
fi

MASTER_PORT=${DEEPEP_CALIBRATION_MASTER_PORT:-$(
    python3 - <<'PY'
import socket

with socket.socket() as sock:
    sock.bind(("", 0))
    print(sock.getsockname()[1])
PY
)}

SSH_USER=${DEEPEP_MPI_SSH_USER:-$(id -un)}
SSH_OPTIONS=(
    -o BatchMode=yes
    -o ConnectTimeout=5
    -o StrictHostKeyChecking=no
    -o UserKnownHostsFile=/dev/null
)

if [[ -z "${PRTE_MCA_plm_ssh_args:-}" ]]; then
    if [[ -n "${DEEPEP_MPI_SSH_PORT:-}" ]]; then
        SSH_PORT_CANDIDATES=("$DEEPEP_MPI_SSH_PORT")
    else
        SSH_PORT_CANDIDATES=(22 1020 1034)
    fi

    SSH_PORT=""
    for candidate in "${SSH_PORT_CANDIDATES[@]}"; do
        if ssh -p "$candidate" "${SSH_OPTIONS[@]}" \
                "${SSH_USER}@${MASTER_ADDR}" \
                'test -x /opt/mpi/bin/prted' >/dev/null 2>&1; then
            SSH_PORT=$candidate
            break
        fi
    done
    if [[ -z "$SSH_PORT" ]]; then
        echo "Cannot find a container SSH endpoint with /opt/mpi/bin/prted" >&2
        echo "Set DEEPEP_MPI_SSH_PORT when using a non-standard port" >&2
        exit 3
    fi

    while read -r host; do
        host=${host#*@}
        ssh -p "$SSH_PORT" "${SSH_OPTIONS[@]}" \
            "${SSH_USER}@${host}" \
            'test -x /opt/mpi/bin/prted'
    done < <(awk 'NF && $1 !~ /^#/ {print $1}' "$HOSTFILE" | sort -u)

    export PRTE_MCA_plm_ssh_args="-p $SSH_PORT \
-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null"
fi

export MASTER_ADDR
export MASTER_PORT
export HSA_USE_SVM=${HSA_USE_SVM:-0}

# Import from the installed package on every node, never from this checkout.
unset PYTHONPATH
unset DEEPEP_CALIBRATION_DIR
unset DEEPEP_CALIBRATION_DISABLE

PYTHON_CODE=$(cat <<'PY'
import os
import socket
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist
import deep_ep

package_dir = Path(deep_ep.__file__).resolve().parent
calibration_dir = package_dir / ".calibration"
calibration_dir.mkdir(parents=True, exist_ok=True)
if not os.access(calibration_dir, os.W_OK):
    raise SystemExit(f"calibration directory is not writable: {calibration_dir}")
os.environ["DEEPEP_CALIBRATION_DIR"] = str(calibration_dir)
os.environ["DEEPEP_CALIBRATION_FORCE"] = "1"
os.environ.pop("DEEPEP_CALIBRATION_DISABLE", None)

rank = int(os.environ["OMPI_COMM_WORLD_RANK"])
world_size = int(os.environ["OMPI_COMM_WORLD_SIZE"])
local_rank = int(os.environ["OMPI_COMM_WORLD_LOCAL_RANK"])

torch.cuda.set_device(local_rank)
os.environ["RANK"] = str(rank)
os.environ["WORLD_SIZE"] = str(world_size)

dist.init_process_group(backend="nccl", init_method="env://")

os.environ["DEEPEP_ENABLE_LL_LAYERED_DEVELOP"] = "0"
os.environ["DEEPEP_ENABLE_LL_LAYERED_OPT"] = "0"
probe = deep_ep.Buffer(
    dist.group.WORLD,
    num_rdma_bytes=8 * 1024 * 1024,
    low_latency_mode=True,
    num_qps_per_rank=24,
    explicitly_destroy=True,
)
from deep_ep.low_latency_calibration import initialize_low_latency_calibration

result = initialize_low_latency_calibration(
    dist.group.WORLD, probe.runtime)
probe.destroy()
dist.barrier()
files = tuple(calibration_dir.rglob("hardware_calibration.json"))
local_ok = torch.tensor(
    [int(result.valid and result.shadow_data_plane_valid and bool(files))],
    dtype=torch.int32, device="cuda"
)
dist.all_reduce(local_ok, op=dist.ReduceOp.MIN)

if local_rank == 0:
    print(
        f"CALIBRATION host={socket.gethostname()} "
        f"directory={calibration_dir} result={asdict(result)}",
        flush=True,
    )
    for path in files:
        print(f"CALIBRATION_FILE host={socket.gethostname()} path={path}", flush=True)

dist.barrier()
dist.destroy_process_group()

if int(local_ok.item()) != 1:
    raise SystemExit("hardware calibration did not produce a valid file")
PY
)

MPI_EXPORT_ARGS=(
    -x PATH
    -x MASTER_ADDR
    -x MASTER_PORT
    -x HSA_USE_SVM
)
if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
    MPI_EXPORT_ARGS+=( -x LD_LIBRARY_PATH )
fi

while read -r name; do
    case "$name" in
        NCCL_*|RCCL_*|GLOO_*|HIP_*)
            MPI_EXPORT_ARGS+=( -x "$name" )
            ;;
    esac
done < <(compgen -e | LC_ALL=C sort -u)

echo "HOSTFILE=$HOSTFILE"
echo "WORLD_SIZE=$WORLD_SIZE"
echo "MASTER_ADDR=$MASTER_ADDR"

mpirun -np "$WORLD_SIZE" \
    --hostfile "$HOSTFILE" \
    --allow-run-as-root \
    --wdir /tmp \
    "${MPI_EXPORT_ARGS[@]}" \
    python3 -c "$PYTHON_CODE"

echo "Hardware calibration completed on $WORLD_SIZE ranks"
