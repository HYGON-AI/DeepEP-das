#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

set -euo pipefail

# 用法：
#   bash tests_mpi/generate_topo_config.sh --dry-run
#       只打印根据 tests_mpi/hostfile 生成的 topo，不写入文件。
#   bash tests_mpi/generate_topo_config.sh
#       通过 MPI 在 hostfile 中每个节点采集 GPU/NIC PCIe 信息，合并校验后写入 tests_mpi/topo.config。
#   bash tests_mpi/generate_topo_config.sh --hostfile tests_mpi/hostfile --output tests_mpi/topo.config
#       指定 hostfile 和输出文件。
#   bash tests_mpi/generate_topo_config.sh --tie-break least-used --dry-run
#       距离相同时按网卡已分配 GPU 数量均分；默认 bw-balanced 会在 BW 8GPU/4SHCA 机器上使用 0,1,0,1,2,3,2,3 的板级均分模式。
# 生成逻辑：
#   先用 hy-smi --showbus 获取 GPU BDF，再从 /sys/class/infiniband/<nic>/device 获取 NIC BDF，
#   最后根据 /sys/bus/pci/devices/<bdf> 的底层 PCIe sysfs 路径距离选择最近 NIC。

HOSTFILE=${HOSTFILE:-tests_mpi/hostfile}
OUTPUT=${OUTPUT:-tests_mpi/topo.config}
SYSFS_PCI_DEVICES=${SYSFS_PCI_DEVICES:-/sys/bus/pci/devices}
METHOD=${METHOD:-pcie}
TIE_BREAK=${TIE_BREAK:-bw-balanced}
DRY_RUN=0
LOCAL_COLLECT=0
NIC_DEVICES=${NIC_DEVICES:-}

usage() {
    cat <<'EOF'
Usage:
  tests_mpi/generate_topo_config.sh [options]

Options:
  --hostfile PATH       MPI hostfile, default tests_mpi/hostfile
  --output PATH         Output topo file, default tests_mpi/topo.config
  --nic-devices LIST    Comma-separated NIC names, e.g. shca_0,shca_1,shca_2,shca_3
  --tie-break MODE      least-used or bw-balanced, default bw-balanced
  --dry-run             Print generated topo instead of writing output
  --local               Probe only current node
  --collect-local       Internal: print current-node probe rows
  -h, --help            Show this help

Generation rule:
  1. Collect GPU BDFs from hy-smi --showbus.
  2. Collect NIC names and NIC BDFs from /sys/class/infiniband/<nic>/device.
  3. For each GPU, choose the NIC with the smallest PCIe sysfs path distance.
  4. If multiple NICs tie at the same distance, balance assignment. On BW
     8-GPU/4-NIC nodes, bw-balanced uses 0,1,0,1,2,3,2,3 as the tie-break
     pattern, which matches the board-level GPU/NIC pairing used by current
     SHCA topo.config.

The output format matches rocSHMEM ROCSHMEM_TOPO_FILE_FORCE:
  <gpu-pci-bdf> <nic-name> <nic-index>
EOF
}

die() {
    echo "error: $*" >&2
    exit 1
}

find_cmd() {
    local name=$1
    shift || true
    local candidates=("$name" "$@")
    local c
    for c in "${candidates[@]}"; do
        if [[ "${c}" = /* && -x "${c}" ]]; then
            printf '%s\n' "${c}"
            return 0
        fi
        if command -v "${c}" >/dev/null 2>&1; then
            command -v "${c}"
            return 0
        fi
    done
    return 1
}

normalize_bus() {
    local bus=${1,,}
    if [[ "${bus}" =~ ^[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$ ]]; then
        printf '0000:%s\n' "${bus}"
    else
        printf '%s\n' "${bus}"
    fi
}

parse_hostfile() {
    local file=$1
    awk '
        /^[[:space:]]*#/ || /^[[:space:]]*$/ { next }
        {
            host=$1
            if (!(host in seen)) {
                print host
                seen[host]=1
            }
        }
    ' "${file}"
}

get_gpu_buses() {
    local hy_smi
    hy_smi=$(find_cmd hy-smi /opt/hyhal/bin/hy-smi /usr/bin/hy-smi /usr/local/bin/hy-smi) || die "hy-smi not found"
    "${hy_smi}" --showbus |
        sed -n 's/.*PCI Bus:[[:space:]]*\([0-9A-Fa-f:.-]*\).*/\1/p' |
        while read -r bus; do normalize_bus "${bus}"; done
}

nic_index_from_name() {
    local nic=$1
    if [[ "${nic}" =~ _([0-9]+)$ ]]; then
        printf '%s\n' "${BASH_REMATCH[1]}"
    else
        printf '%s\n' "9999"
    fi
}

sort_nic_lines() {
    awk '{ n=$1; sub(/^.*_/, "", n); if (n !~ /^[0-9]+$/) n=9999; print n, $0 }' |
        sort -n -k1,1 |
        cut -d' ' -f2-
}

nic_is_active() {
    local nic=$1
    if [[ -r "/sys/class/infiniband/${nic}/ports/1/state" ]]; then
        grep -qi 'ACTIVE' "/sys/class/infiniband/${nic}/ports/1/state"
        return $?
    fi
    return 0
}

get_nic_bdfs() {
    local names=()
    local nic
    if [[ -n "${NIC_DEVICES}" ]]; then
        IFS=',' read -r -a names <<< "${NIC_DEVICES}"
    else
        for p in /sys/class/infiniband/*; do
            [[ -e "${p}" ]] || continue
            names+=("$(basename "${p}")")
        done
    fi

    for nic in "${names[@]}"; do
        [[ -n "${nic}" ]] || continue
        [[ -e "/sys/class/infiniband/${nic}/device" ]] || continue
        nic_is_active "${nic}" || continue
        printf '%s %s\n' "${nic}" "$(basename "$(readlink -f "/sys/class/infiniband/${nic}/device")")"
    done | sort_nic_lines
}

pci_path() {
    local bdf
    bdf=$(normalize_bus "$1")
    readlink -f "${SYSFS_PCI_DEVICES}/${bdf}" 2>/dev/null || true
}

pci_tree_distance() {
    local a=$1
    local b=$2
    local pa pb common i len_a len_b
    pa=$(pci_path "${a}")
    pb=$(pci_path "${b}")
    [[ -n "${pa}" && -n "${pb}" ]] || {
        printf '999999\n'
        return 0
    }

    IFS='/' read -r -a arr_a <<< "${pa#/}"
    IFS='/' read -r -a arr_b <<< "${pb#/}"
    common=0
    len_a=${#arr_a[@]}
    len_b=${#arr_b[@]}
    for ((i = 0; i < len_a && i < len_b; i++)); do
        [[ "${arr_a[$i]}" == "${arr_b[$i]}" ]] || break
        common=$((common + 1))
    done
    printf '%s\n' $((len_a + len_b - 2 * common))
}

bus_hex_key() {
    local bus=${1,,}
    bus=${bus#0000:}
    bus=${bus/:/}
    bus=${bus/.}
    printf '%s\n' "${bus}"
}

render_topo_from_local_data() {
    local gpu_text=$1
    local nic_text=$2
    local -a gpu_buses=()
    local -a nic_names=()
    local -a nic_bdfs=()
    local -a assigned=()
    local item nic bdf
    local gpu best_idx best_dist best_assigned dist usage i gpu_idx bw_idx chosen_idx

    read -r -a gpu_buses <<< "${gpu_text}"
    for item in ${nic_text}; do
        nic=${item%%=*}
        bdf=${item#*=}
        nic_names+=("${nic}")
        nic_bdfs+=("$(normalize_bus "${bdf}")")
        assigned+=(0)
    done

    [[ ${#gpu_buses[@]} -gt 0 ]] || die "no GPU buses found"
    [[ ${#nic_names[@]} -gt 0 ]] || die "no NIC BDFs found"

    for ((gpu_idx = 0; gpu_idx < ${#gpu_buses[@]}; gpu_idx++)); do
        gpu=${gpu_buses[$gpu_idx]}
        gpu=$(normalize_bus "${gpu}")
        best_idx=-1
        best_dist=999999
        local -a best_candidates=()
        for ((i = 0; i < ${#nic_names[@]}; i++)); do
            dist=$(pci_tree_distance "${gpu}" "${nic_bdfs[$i]}")
            if (( dist < best_dist )); then
                best_dist=${dist}
                best_candidates=("${i}")
            elif (( dist == best_dist )); then
                best_candidates+=("${i}")
            fi
        done

        chosen_idx=-1
        if [[ "${TIE_BREAK}" == "bw-balanced" && ${#gpu_buses[@]} -eq 8 && ${#nic_names[@]} -eq 4 ]]; then
            case "${gpu_idx}" in
                0|2) bw_idx=0 ;;
                1|3) bw_idx=1 ;;
                4|6) bw_idx=2 ;;
                5|7) bw_idx=3 ;;
                *) bw_idx=-1 ;;
            esac
            for i in "${best_candidates[@]}"; do
                if (( i == bw_idx )); then
                    chosen_idx=${bw_idx}
                    break
                fi
            done
        fi

        if (( chosen_idx < 0 )); then
            best_assigned=999999
            for i in "${best_candidates[@]}"; do
                usage=${assigned[$i]}
                if (( usage < best_assigned )); then
                    best_assigned=${usage}
                    chosen_idx=${i}
                fi
            done
        fi

        best_idx=${chosen_idx}
        (( best_idx >= 0 )) || die "failed to map GPU ${gpu}"
        printf '%s %s %s\n' "${gpu}" "${nic_names[$best_idx]}" "${best_idx}"
        assigned[$best_idx]=$((assigned[$best_idx] + 1))
    done
}

collect_local() {
    local gpu_text nic_text
    gpu_text=$(get_gpu_buses | xargs)
    nic_text=$(get_nic_bdfs | awk '{print $1 "=" $2}' | xargs)
    [[ -n "${gpu_text}" ]] || die "no GPU buses collected"
    [[ -n "${nic_text}" ]] || die "no NIC BDFs collected"
    printf 'HOST=%s\n' "$(hostname)"
    printf 'GPUS=%s\n' "${gpu_text}"
    printf 'NICS=%s\n' "${nic_text}"
    printf 'TOPO_BEGIN\n'
    render_topo_from_local_data "${gpu_text}" "${nic_text}"
    printf 'TOPO_END\n'
}

merge_probe_output() {
    awk '
        /^HOST=/ { host=$0; next }
        /^TOPO_BEGIN$/ { in_topo=1; next }
        /^TOPO_END$/ { in_topo=0; next }
        in_topo && NF == 3 {
            line=$0
            bus=$1
            if (seen[bus] && seen[bus] != line) {
                printf("conflicting topo mapping for %s: %s vs %s\n", bus, seen[bus], line) > "/dev/stderr"
                exit 2
            }
            seen[bus]=line
        }
        END {
            for (bus in seen) print seen[bus]
        }
    ' | sort
}

run_mpi_collect() {
    local -a hosts=()
    local h
    mapfile -t hosts < <(parse_hostfile "${HOSTFILE}")
    [[ ${#hosts[@]} -gt 0 ]] || die "no hosts found in ${HOSTFILE}"

    mpirun --allow-run-as-root \
        --hostfile "${HOSTFILE}" \
        -np "${#hosts[@]}" \
        --map-by ppr:1:node \
        bash "$(realpath "$0")" --collect-local
}

main() {
    local local_only=0
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --hostfile)
                HOSTFILE=$2
                shift 2
                ;;
            --output)
                OUTPUT=$2
                shift 2
                ;;
            --nic-devices)
                NIC_DEVICES=$2
                shift 2
                ;;
            --tie-break)
                TIE_BREAK=$2
                [[ "${TIE_BREAK}" == "least-used" || "${TIE_BREAK}" == "bw-balanced" ]] || die "invalid --tie-break ${TIE_BREAK}"
                shift 2
                ;;
            --dry-run)
                DRY_RUN=1
                shift
                ;;
            --local)
                local_only=1
                shift
                ;;
            --collect-local)
                LOCAL_COLLECT=1
                shift
                ;;
            -h|--help)
                usage
                return 0
                ;;
            *)
                die "unknown argument: $1"
                ;;
        esac
    done

    if (( LOCAL_COLLECT )); then
        collect_local
        return 0
    fi

    local topo_text
    if (( local_only )); then
        topo_text=$(collect_local | merge_probe_output)
    else
        topo_text=$(run_mpi_collect | merge_probe_output)
    fi

    if (( DRY_RUN )); then
        printf '%s\n' "${topo_text}"
    else
        printf '%s\n' "${topo_text}" > "${OUTPUT}"
        echo "wrote ${OUTPUT} with $(printf '%s\n' "${topo_text}" | awk 'NF == 3 {n++} END {print n+0}') GPU mappings" >&2
    fi
}

if [[ "${GENERATE_TOPO_CONFIG_LIB_ONLY:-0}" != "1" ]]; then
    main "$@"
fi
