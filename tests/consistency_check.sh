#!/bin/bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
#
# 节点间高吞吐（norm）一致性检验脚本
#
# 用法：
#   1) 运行（每个节点执行一次，与 run_test.sh 类似；所有节点需使用同一份代码和同一组环境变量）
#        bash consistency_check.sh run <nnodes> <node-rank> <label>
#      例（4 节点 EP32）：
#        # 节点 0..3 上分别执行：
#        bash consistency_check.sh run 4 <node-rank> baseline
#        bash consistency_check.sh run 4 <node-rank> candidate
#      （PYTHONPATH 决定测试哪个 deep_ep 版本，例如指向某个 wheel 目录或源码目录）
#
#   2) 对比两次运行（任意节点执行一次即可，结果在共享目录里）
#        bash consistency_check.sh compare <labelA> <labelB> [expected_ranks]
#      例：
#        bash consistency_check.sh compare baseline candidate 32
#
# 环境变量：
#   MASTER_ADDR       主节点 IP，run 时必须设置
#   MASTER_PORT       主节点端口，默认 1234
#   CONSISTENCY_DIR   共享结果目录，默认当前目录下的 consistency
#   SEED              随机种子，默认 0
#
# 判定方式：
#   在相同 seed 下运行 test_internode.test_main 的全部正确性用例（跳过性能 tuning），
#   每个 rank 把 dispatch 输出张量的 hash 累加值写入 <dir>/<label>/rank_XXX.hash。
#   对比时要求两次运行的 rank 数量一致，且每个 rank 的 hash 完全相同。

set -u

DIR="${CONSISTENCY_DIR:-$PWD/consistency}"
MASTER_PORT="${MASTER_PORT:-1234}"
SEED="${SEED:-0}"

cmd="${1:-}"
case "$cmd" in
  run)
    if [ $# -lt 4 ]; then
      echo "Usage: $0 run <nnodes> <node-rank> <label>"
      exit 1
    fi
    NNODES=$2
    NODE_RANK=$3
    LABEL=$4
    : "${MASTER_ADDR:?Set MASTER_ADDR to the address of node 0}"
    mkdir -p "$DIR/$LABEL" || exit 1
    OUT=$(cd "$DIR/$LABEL" && pwd) || exit 1
    cd "$(dirname "$(realpath "$0")")" || exit 1
    echo "LABEL=$LABEL NODE_RANK=$NODE_RANK NNODES=$NNODES SEED=$SEED DEEP_EP=$(python -c 'import deep_ep;print(deep_ep.__file__)' 2>/dev/null)"
    LOG="$OUT/node${NODE_RANK}.log"
    torchrun --nproc-per-node=1 --nnodes="$NNODES" --node-rank="$NODE_RANK" \
        --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
        ./consistency_check.py --seed "$SEED" --out-dir "$OUT" > "$LOG" 2>&1
    rc=$?
    echo "EXIT_CODE=$rc LOG=$LOG"
    grep 'CONSISTENCY_HASH' "$LOG" | sort -t= -k2 -n
    exit $rc
    ;;

  compare)
    if [ $# -lt 3 ]; then
      echo "Usage: $0 compare <labelA> <labelB> [expected_ranks]"
      exit 1
    fi
    A="$DIR/$2"
    B="$DIR/$3"
    EXPECT="${4:-0}"
    if ! [[ "$EXPECT" =~ ^(0|[1-9][0-9]*)$ ]]; then
      echo "ERROR: invalid expected_ranks: $EXPECT"
      exit 2
    fi
    for d in "$A" "$B"; do
      if [ ! -d "$d" ]; then
        echo "ERROR: 结果目录不存在: $d"
        exit 2
      fi
    done
    shopt -s nullglob
    files_a=("$A"/rank_*.hash)
    files_b=("$B"/rank_*.hash)
    na=${#files_a[@]}
    nb=${#files_b[@]}
    if [ "$na" -eq 0 ] || [ "$nb" -eq 0 ]; then
      echo "ERROR: 没有找到 rank hash 文件（$A: $na, $B: $nb）"
      exit 2
    fi
    if [ "$na" -ne "$nb" ]; then
      echo "❌ 不一致：rank 数量不同（$A: $na, $B: $nb）"
      exit 1
    fi
    if [ "$EXPECT" -gt 0 ] && [ "$na" -ne "$EXPECT" ]; then
      echo "❌ 不一致：期望 $EXPECT 个 rank，实际 $na 个"
      exit 1
    fi
    mismatch=0
    for ((rank=0; rank<na; rank++)); do
      printf -v file 'rank_%03d.hash' "$rank"
      values=()
      for d in "$A" "$B"; do
        mapfile -t rows < "$d/$file" || exit 2
        if [[ ${#rows[@]} != 1 || ! ${rows[0]} =~ ^${rank}[[:blank:]]-?[0-9]+$ ]]; then
          echo "ERROR: invalid rank or hash in $d/$file"
          exit 2
        fi
        values+=("${rows[0]}")
      done
      if [[ ${values[0]} != "${values[1]}" ]]; then
        echo "$file: $2=${values[0]} $3=${values[1]}"
        mismatch=1
      fi
    done
    if ((mismatch)); then
      echo "❌ 一致性检验失败：存在不一致的 rank（A=$2, B=$3）"
      exit 1
    fi
    echo "✅ 一致性检验通过：$na 个 rank 的 hash 完全一致（A=$2, B=$3）"
    ;;

  *)
    echo "Usage:"
    echo "  $0 run <nnodes> <node-rank> <label>"
    echo "  $0 compare <labelA> <labelB> [expected_ranks]"
    exit 1
    ;;
esac
