# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""节点间高吞吐（norm）一致性检验。

在固定 seed 的相同输入下，运行 test_internode.test_main 的正确性校验路径
（skip_benchmark=True，不做性能 tuning），把每个 rank 计算出的输出 hash
写入 <out-dir>/rank_XXX.hash，供 consistency_check.sh 对比两次运行的校验和。
由 consistency_check.sh 通过 torchrun 启动（每节点 1 个 torchrun，内部 spawn 8 进程）。
"""
import argparse
import os

import torch
import torch.distributed as dist

import deep_ep
from utils import init_dist
import test_internode


def get_hidden_bytes(args: argparse.Namespace) -> int:
    x = torch.ones((args.num_tokens, args.hidden), dtype=torch.bfloat16)
    t = x[0] if isinstance(x, tuple) else x
    return t.size(1) * max(t.element_size(), 2)


def test_loop(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    num_nodes = int(os.getenv('WORLD_SIZE', 1))
    rank, num_ranks, group = init_dist(local_rank, num_local_ranks)

    num_sms = 60
    deep_ep.Buffer.set_num_sms(num_sms)

    hidden_bytes = get_hidden_bytes(args)
    num_nvl_bytes, num_rdma_bytes = 0, 0
    for config in (deep_ep.Buffer.get_dispatch_config(group.size()),
                   deep_ep.Buffer.get_combine_config(group.size())):
        num_nvl_bytes = max(config.get_nvl_buffer_size_hint(hidden_bytes, group.size()), num_nvl_bytes)
        num_rdma_bytes = max(config.get_rdma_buffer_size_hint(hidden_bytes, group.size()), num_rdma_bytes)

    buffer = deep_ep.Buffer(group, num_nvl_bytes, num_rdma_bytes, low_latency_mode=False,
                            num_qps_per_rank=num_sms, explicitly_destroy=True)
    assert num_local_ranks == 8 and num_ranks > 8

    torch.manual_seed(rank + args.seed)
    hash_value = test_internode.test_main(args, num_sms, local_rank, num_local_ranks,
                                          num_ranks, num_nodes, rank, buffer, group,
                                          skip_benchmark=True)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f'rank_{rank:03d}.hash'), 'w') as f:
        f.write(f'{rank} {hash_value}\n')
    print(f'CONSISTENCY_HASH rank={rank} seed={args.seed} value={hash_value}', flush=True)

    buffer.destroy()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Internode high-throughput consistency check')
    parser.add_argument('--num-processes', type=int, default=8)
    parser.add_argument('--num-tokens', type=int, default=4096)
    parser.add_argument('--hidden', type=int, default=7168)
    parser.add_argument('--num-topk-groups', type=int, default=None)
    parser.add_argument('--num-topk', type=int, default=8)
    parser.add_argument('--num-experts', type=int, default=256)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out-dir', type=str, required=True)
    args = parser.parse_args()

    if args.num_topk_groups is None:
        args.num_topk_groups = min(int(os.getenv('WORLD_SIZE', 1)), 4)
    args.pressure_test_mode = 0
    args.test_ll_compatibility = False

    torch.multiprocessing.spawn(test_loop, args=(args.num_processes, args), nprocs=args.num_processes)
