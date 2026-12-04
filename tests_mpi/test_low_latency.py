# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

import argparse
import json
import os
import random
import torch
import torch.distributed as dist
import socket
from functools import partial
from typing import Literal, Set

import deep_ep
from utils import init_dist, bench, bench_kineto, calc_diff, hash_tensor, per_token_cast_pg_back, per_token_cast_pc_back


def simulate_failure_and_skip(rank: int, api: Literal["dispatch", "combine", "clean"], expected_masked_ranks: Set[int]):
    # Simulates rank failure when the rank first calls the corresponding communication API
    failed_api_ranks = {
        # API -> rank to fail (rank fails when it first calls the corresponding communication API)
        'dispatch': 1,
        'combine': 3,
        'clean': 5
    }
    if rank in expected_masked_ranks:
        # Rank already failed
        return True
    if api in failed_api_ranks.keys():
        expected_masked_ranks.add(failed_api_ranks[api])
        if failed_api_ranks[api] == rank:
            print(f"Rank {rank} failed when first calling {api} communication API, exit...", flush=True)
            return True
    return False


def query_mask_buffer_and_check(api: Literal["dispatch", "combine", "clean"], buffer: deep_ep.Buffer, mask_status: torch.Tensor,
                                expected_masked_ranks: Set[int]):
    buffer.low_latency_query_mask_buffer(mask_status)
    assert set(mask_status.nonzero().squeeze(-1).tolist()) == expected_masked_ranks


def ceil_div(a, b):
    return (a + b - 1) // b


def test_main(num_tokens: int,
              hidden: int,
              num_experts: int,
              num_topk: int,
              rank: int,
              num_ranks: int,
              group: dist.ProcessGroup,
              buffer: deep_ep.Buffer,
              enable_combine_overlap: bool = False,
              use_logfmt: bool = False,
              seed: int = 0,
              perf_quant_type: int = 2,
              perf_quant_group_size: int = 128,
              perf_warmups: int = 50,
              perf_tests: int = 50):
    enable_ll_layered_opt = deep_ep.Buffer.is_ll_layered_opt_enabled(num_ranks)
    enable_ll_layered_develop = deep_ep.Buffer.is_ll_layered_develop_enabled(num_ranks)
    enable_ll_layered_backend = enable_ll_layered_opt or enable_ll_layered_develop
    recv_hook_modes = (False,) if enable_ll_layered_backend else (False, True)
    test_pattern = os.getenv('DEEPEP_TEST_PATTERN', 'peer_r100').lower()
    torch.manual_seed(seed + rank)
    random.seed(seed + rank)
    if rank == 0:
        print(f"enable_ll_layered_opt={enable_ll_layered_opt}, enable_ll_layered_develop={enable_ll_layered_develop}, "
              f"pattern={test_pattern}, enable_combine_overlap={enable_combine_overlap}, use_logfmt={use_logfmt}")

    assert not (use_logfmt and enable_combine_overlap), \
        "use_logfmt=True and enable_combine_overlap conflict"
    assert num_experts % num_ranks == 0
    num_local_experts = num_experts // num_ranks

    # NOTES: the integers greater than 256 exceed the BF16 precision limit
    rank_offset = 128
    assert num_ranks - rank_offset < 257, 'Too many ranks (exceeding test precision limit)'

    x = torch.ones((num_tokens, hidden), dtype=torch.bfloat16, device='cuda') * (rank - rank_offset)
    x[:, -128:] = torch.arange(num_tokens, device='cuda').to(torch.bfloat16).view(-1, 1)
    x_list = [x]
    for _ in range(4 if use_logfmt else 0):
        # NOTES: make more LogFMT casts and also with some BF16
        x_list.append(torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda') * 0.5 * random.random())
    # NOTES: the last one is for performance testing
    # Most of the values in the perf case is lower than the threshold, casting most channels
    x_list.append(torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda') * 0.1)

    scores = torch.randn((num_tokens, num_experts), dtype=torch.float32, device='cuda').abs() + 1
    topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=True)[1]
    topk_weights = torch.randn((num_tokens, num_topk), dtype=torch.float32, device='cuda').abs()

    # Optional deterministic traffic-shape control for the layered A/B tests.
    # The default remains the historical random (approximately balanced) case.
    deterministic_patterns = {
        'balanced', 'peer_r100', 'peer_r75', 'peer_r67', 'peer_r50',
        'peer_r33', 'peer_r25', 'peer_skew_25_75_75',
        'peer_skew_25_25_75',
    }
    if test_pattern in deterministic_patterns:
        from layered_perf.generate_layered_distributions import build_layered_topk
        topk_idx = build_layered_topk(
            num_tokens=num_tokens, num_experts=num_experts,
            num_topk=num_topk, num_ranks=num_ranks, rank=rank,
            pattern=test_pattern, device=torch.device('cuda'), seed=seed)
    elif test_pattern in ('node_hot', 'unbalanced'):
        num_nodes = num_ranks // 8
        experts_per_node = num_experts // num_nodes
        source_node = rank // 8
        hot_node = (source_node + 1) % num_nodes if num_nodes > 1 else source_node
        hot_start = hot_node * experts_per_node
        hot_experts = hot_start + torch.arange(num_topk, device='cuda') % experts_per_node
        topk_idx = hot_experts.view(1, -1).expand(num_tokens, -1).clone()
    else:
        raise ValueError(f'Unsupported DEEPEP_TEST_PATTERN={test_pattern}')

    # Deterministic layered patterns must retain their exact record ratios.
    if test_pattern not in deterministic_patterns:
        for _ in range(10):
            topk_idx[random.randint(0, num_tokens - 1), random.randint(0, num_topk - 1)] = -1

    all_topk_idx = torch.empty((num_ranks, num_tokens, num_topk), dtype=topk_idx.dtype, device='cuda')
    dist.all_gather_into_tensor(all_topk_idx, topk_idx, group=group)

    # For failure simulation and shrink testing
    mask_status = torch.zeros((num_ranks,), dtype=torch.int, device='cuda')
    expected_masked_ranks = set()

    # Check dispatch correctness
    do_check = True
    hash_value, num_times = 0, 0
    for x_i, current_x in enumerate(x_list):
        for return_recv_hook in recv_hook_modes:
            if enable_combine_overlap and (not return_recv_hook):  # return_recv_hook 为False 时，不能启用 overlop
                continue

            for quant_type in (0, 1, 2, 3,): # 0: 不量化, 1: int8, 2: FP8_E4M3, 3: FP8_UE8M0 (仅支持round_scale=True), 4: FP8_E5M2
                dispatch_use_quant = quant_type > 0
                for fp8_round_scale in (False, True) if (quant_type != 3 and not enable_ll_layered_backend) else (True,):
                    for quant_group_size in (0, 128,):
                        if quant_type == 3 and (fp8_round_scale == False or quant_group_size == 0):
                            continue

                        num_times += 1
                        for _ in range((num_times % 2) + 1):
                            packed_recv_x, packed_recv_count, handle, event, hook = \
                                buffer.low_latency_dispatch(current_x, topk_idx, topk_weights, num_tokens, num_experts,
                                                            quant_type=quant_type, fp8_round_scale=fp8_round_scale, quant_group_size=quant_group_size,
                                                            async_finish=not return_recv_hook, return_recv_hook=return_recv_hook)
                            hook() if return_recv_hook else event.current_stream_wait()
                        packed_recv_x = (packed_recv_x[0], packed_recv_x[1].contiguous()) if dispatch_use_quant else packed_recv_x
                        if not dispatch_use_quant:
                            simulated_gemm_x = packed_recv_x.clone()
                        elif quant_group_size == 0:
                            simulated_gemm_x = per_token_cast_pc_back(packed_recv_x[0].view(-1, hidden), packed_recv_x[1].reshape(-1)).view(packed_recv_x[0].shape)
                        elif quant_group_size == 128:
                            simulated_gemm_x = per_token_cast_pg_back(packed_recv_x[0].view(-1, hidden), packed_recv_x[1].view(-1, hidden // 128)).view(packed_recv_x[0].shape)
                        for i in range(num_local_experts if do_check else 0):
                            expert_id = rank * num_local_experts + i
                            if not dispatch_use_quant:
                                recv_x = packed_recv_x[i]
                            elif quant_group_size == 0:
                                recv_x = per_token_cast_pc_back(packed_recv_x[0][i], packed_recv_x[1][i])
                            elif quant_group_size == 128:
                                recv_x = per_token_cast_pg_back(packed_recv_x[0][i], packed_recv_x[1][i])
                            recv_count, recv_src_info, recv_layout_range = packed_recv_count[i], handle[0][i], handle[6][i]

                            # Check expert indices
                            int_mask = (2 ** 32) - 1
                            num_valid_tokens = recv_count.item()
                            assert num_valid_tokens == (
                                    recv_layout_range
                                    & int_mask).sum().item(), f'{num_valid_tokens} != {recv_layout_range & int_mask}.sum().item()'
                            assert num_valid_tokens == (all_topk_idx == expert_id).sum(dim=[1, 2])[mask_status == 0].sum().item(
                            ), f'{num_valid_tokens} != {(all_topk_idx == expert_id).sum(dim=[1, 2])[mask_status == 0].sum().item()}'

                            if num_valid_tokens == 0:
                                continue
                            # Check received data
                            if current_x is x:
                                recv_x = recv_x[:num_valid_tokens]
                                recv_x_amin = recv_x[:, :-128].amin(dim=-1)
                                recv_x_amax = recv_x[:, :-128].amax(dim=-1)

                                if enable_combine_overlap:
                                    recv_src_info = recv_src_info[:num_valid_tokens] & int_mask  # 掩掉多余的信息
                                else:
                                    recv_src_info = recv_src_info[:num_valid_tokens]

                                assert torch.equal(recv_x_amin, recv_x_amax)

                                if dispatch_use_quant and not enable_ll_layered_backend:
                                    assert calc_diff(recv_x[:, -1], recv_src_info.view(-1)) < 0.007

                                assert torch.equal(recv_x_amin, recv_x[:, :-128].amax(dim=-1))
                                if quant_group_size != 0:
                                    if not enable_ll_layered_backend:
                                        if fp8_round_scale:
                                            assert calc_diff(recv_x[:, -1], recv_src_info.view(-1)) < 0.007
                                        else:
                                            assert (recv_x[:, -128:] - recv_src_info.view(-1, 1) % num_tokens).sum().item() == 0
                                    for j in range(num_ranks):
                                        begin_idx, count = (recv_layout_range[j] >> 32).item(), (recv_layout_range[j] & int_mask).item()
                                        if not fp8_round_scale:
                                            assert (recv_x_amin == j - rank_offset).sum().item() == (all_topk_idx[j] == expert_id).sum().item()
                                            assert (recv_x[begin_idx:begin_idx + count, :-128] - j + rank_offset).sum().item() == 0

                            if dispatch_use_quant:
                                hash_value ^= hash_tensor(packed_recv_x[0][i, :num_valid_tokens])
                                hash_value ^= hash_tensor(packed_recv_x[1][i, :num_valid_tokens])
                            else:
                                hash_value ^= hash_tensor(packed_recv_x[i, :num_valid_tokens])

                        # Check combine correctness
                        for zero_copy in (False,) if (use_logfmt or enable_ll_layered_backend) else (False, True,):
                            if zero_copy:
                                buffer.get_next_low_latency_combine_buffer(handle)[:, :, :] = simulated_gemm_x
                            out = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
                            if enable_combine_overlap:
                                block_m, threshold, num_sms = 64, 10, 3
                                total_num_per_expert = ceil_div(num_tokens * num_ranks, block_m)  # 每个本地专家 总的信号数
                                comp_signal = torch.zeros(num_local_experts * total_num_per_expert, dtype=torch.int32, device='cuda')

                                for i in range(num_local_experts):
                                    vaild_num = ceil_div(packed_recv_count[i], block_m)
                                    comp_signal[i * total_num_per_expert:i * total_num_per_expert + vaild_num] = threshold
                                combined_x, event, hook = buffer.low_latency_combine(simulated_gemm_x,
                                                                                     topk_idx,
                                                                                     topk_weights,
                                                                                     handle,
                                                                                     packed_recv_count=packed_recv_count,
                                                                                     comp_signal=comp_signal,
                                                                                     block_m=block_m,
                                                                                     threshold=threshold,
                                                                                     num_sms=num_sms,
                                                                                     async_finish=not return_recv_hook,
                                                                                     zero_copy=zero_copy,
                                                                                     return_recv_hook=return_recv_hook,
                                                                                     out=out)
                            else:
                                combined_x, event, hook = buffer.low_latency_combine(simulated_gemm_x,
                                                                                     topk_idx,
                                                                                     topk_weights,
                                                                                     handle,
                                                                                     use_logfmt=use_logfmt,
                                                                                     async_finish=not return_recv_hook,
                                                                                     zero_copy=zero_copy,
                                                                                     return_recv_hook=return_recv_hook,
                                                                                     out=out)

                            hook() if return_recv_hook else event.current_stream_wait()
                            if do_check:
                                diff = calc_diff(current_x * topk_weights.masked_fill(topk_idx == -1, 0).sum(dim=1).view(-1, 1), combined_x)
                                assert torch.isnan(combined_x).sum().item() == 0
                                # if not fp8_round_scale:
                                # Across four SHCA nodes, the BF16 reduction order is not
                                # identical to the single-node/reference order.  Keep the
                                # 2-node threshold unchanged; use a small, explicit margin
                                # for the 32-rank reduction instead of treating round-off as
                                # a communication correctness failure.
                                if num_ranks >= 32:
                                    correctness_tol = 2e-3 if dispatch_use_quant else 3e-5
                                else:
                                    correctness_tol = 9e-4 if dispatch_use_quant else 1e-5
                                assert diff < correctness_tol, f'Error: diff={diff}, tol={correctness_tol}, dispatch_use_quant={dispatch_use_quant}, zero_copy={zero_copy}'
                                hash_value ^= hash_tensor(combined_x)

                        if rank == 0:
                            print(f"data:{x_i}, return_recv_hook:{return_recv_hook}, quant_type:{quant_type}, ", 
                                  f"fp8_round_scale:{fp8_round_scale}, quant_group_size:{quant_group_size} pass")

    print("deep_ep 全部正确性测试完成")
    print(f'DEEPEP_CORRECTNESS rank={rank} status=PASS', flush=True)
    if enable_combine_overlap:
        return hash_value

    # noinspection PyShadowingNames
    def large_gemm_with_hook(hook):
        mat_0 = torch.randn((8192, 8192), dtype=torch.float, device='cuda')
        mat_1 = torch.randn((8192, 8192), dtype=torch.float, device='cuda')
        mat_0 @ mat_1
        mat_0 @ mat_1
        hook()

    # noinspection PyShadowingNames
    def test_func(return_recv_hook: bool):
        recv_x, recv_count, handle, event, hook = \
            buffer.low_latency_dispatch(current_x, topk_idx, topk_weights, num_tokens, num_experts,
                                        quant_type=perf_quant_type,
                                        quant_group_size=perf_quant_group_size,
                                        fp8_round_scale=(perf_quant_type == 3),
                                        async_finish=False, return_recv_hook=return_recv_hook)
        large_gemm_with_hook(hook) if return_recv_hook else None
        combined_x, event, hook = buffer.low_latency_combine(simulated_gemm_x,
                                                             topk_idx,
                                                             topk_weights,
                                                             handle,
                                                             use_logfmt=use_logfmt,
                                                             return_recv_hook=return_recv_hook)
        large_gemm_with_hook(hook) if return_recv_hook else None

    # Calculate bandwidth
    if perf_quant_type == 0:
        dispatch_payload_bytes = hidden * 2 + 16
    elif perf_quant_type in (1, 2):
        scale_bytes = 4 if perf_quant_group_size == 0 else (
            (hidden + perf_quant_group_size - 1) // perf_quant_group_size) * 4
        dispatch_payload_bytes = hidden + scale_bytes + 16
    elif perf_quant_type == 3:
        dispatch_payload_bytes = hidden + (
            (hidden + perf_quant_group_size - 1) // perf_quant_group_size) * 4 + 16
    else:
        raise ValueError(f'Unsupported perf quant type: {perf_quant_type}')
    num_bf16_bytes = hidden * 2
    num_dispatch_comm_bytes, num_combine_comm_bytes = 0, 0
    for i in range(num_tokens):
        num_selections = (topk_idx[i] != -1).sum().item()
        num_dispatch_comm_bytes += dispatch_payload_bytes * num_selections
        num_combine_comm_bytes += num_bf16_bytes * num_selections

    # Dispatch + combine testing
    avg_t, min_t, max_t = bench(
        partial(test_func, return_recv_hook=False),
        num_warmups=perf_warmups, num_tests=perf_tests)
    critical_total = torch.tensor(avg_t, dtype=torch.float64, device='cuda')
    dist.all_reduce(critical_total, op=dist.ReduceOp.MAX, group=group)
    local_total_bw = (num_dispatch_comm_bytes + num_combine_comm_bytes) / 1e9 / avg_t
    critical_total_bw = torch.tensor(local_total_bw, dtype=torch.float64, device='cuda')
    dist.all_reduce(critical_total_bw, op=dist.ReduceOp.MIN, group=group)
    print(f'[rank {rank}] Dispatch + combine bandwidth: {(num_dispatch_comm_bytes + num_combine_comm_bytes) / 1e9 / avg_t:.2f} GB/s, '
          f'avg_t={avg_t * 1e6:.2f} us, min_t={min_t * 1e6:.2f} us, max_t={max_t * 1e6:.2f} us',
          flush=True)

    # Separate profiling
    critical_dispatch_us = None
    critical_combine_us = None
    for return_recv_hook in recv_hook_modes:
        group.barrier()
        dispatch_t, combine_t = bench_kineto(partial(test_func, return_recv_hook=return_recv_hook),
                                             kernel_names=('dispatch', 'combine'),
                                             barrier_comm_profiling=True,
                                             suppress_kineto_output=True,
                                             num_kernels_per_period=2 if return_recv_hook else 1)
        if not return_recv_hook:
            critical_components = torch.tensor(
                [dispatch_t, combine_t], dtype=torch.float64, device='cuda')
            dist.all_reduce(critical_components, op=dist.ReduceOp.MAX, group=group)
            critical_dispatch_us = critical_components[0].item() * 1e6
            critical_combine_us = critical_components[1].item() * 1e6
            print(f'[rank {rank}] Dispatch bandwidth: {num_dispatch_comm_bytes / 1e9 / dispatch_t:.2f} GB/s, avg_t={dispatch_t * 1e6:.2f} us | '
                  f'Combine bandwidth: {num_combine_comm_bytes / 1e9 / combine_t:.2f} GB/s, avg_t={combine_t * 1e6:.2f} us',
                  flush=True)
        else:
            print(f'[rank {rank}] Dispatch send/recv time: {dispatch_t[0] * 1e6:.2f} + {dispatch_t[1] * 1e6:.2f} us | '
                  f'Combine send/recv time: {combine_t[0] * 1e6:.2f} + {combine_t[1] * 1e6:.2f} us',
                  flush=True)
    if rank == 0:
        result = {
            'schema_version': 1,
            'world_size': num_ranks,
            'tokens': num_tokens,
            'hidden': hidden,
            'experts': num_experts,
            'topk': num_topk,
            'pattern': test_pattern,
            'quant_type': perf_quant_type,
            'quant_group_size': perf_quant_group_size,
            'warmups': perf_warmups,
            'tests': perf_tests,
            'endpoint_all_rank_max_us': critical_total.item() * 1e6,
            'endpoint_min_rank_bw_gbps': critical_total_bw.item(),
            'dispatch_all_rank_max_us': critical_dispatch_us,
            'combine_all_rank_max_us': critical_combine_us,
        }
        print('DEEPEP_PERF_RESULT ' + json.dumps(result, sort_keys=True), flush=True)
    return hash_value


# noinspection PyUnboundLocalVariable,PyShadowingNames
def test_loop(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    rank, num_ranks, group = init_dist(args.rank, args.world_size, args.local_rank, args.dist_url)
    num_nodes = args.world_size // args.num_processes

    hostname = socket.gethostname()
    ip = socket.gethostbyname(hostname)
    print(f"rank={rank}, num_ranks={num_ranks}, num_nodes={num_nodes}, ip={ip}")

    num_tokens, hidden = args.num_tokens, args.hidden
    num_topk, num_experts = args.num_topk, args.num_experts

    enable_combine_overlap = args.enable_combine_overlap

    num_rdma_bytes = deep_ep.Buffer.get_low_latency_rdma_size_hint(num_tokens, hidden, num_ranks, num_experts,
                                                                   num_topk=num_topk)
    if rank == 0:
        print(f'Allocating buffer size: {num_rdma_bytes / 1e6} MB ...', flush=True)
    buffer = deep_ep.Buffer(group,
                            num_rdma_bytes=num_rdma_bytes,
                            low_latency_mode=True,
                            num_qps_per_rank=num_experts // num_ranks,
                            allow_nvlink_for_low_latency_mode=not args.disable_nvlink,
                            explicitly_destroy=True,
                            allow_mnnvl=args.allow_mnnvl,
                            enable_combine_overlap=enable_combine_overlap,
                            )
    print("deep_ep 初始化完成")
    test_main(num_tokens,
              hidden,
              num_experts,
              num_topk,
              rank,
              num_ranks,
              group,
              buffer,
              use_logfmt=args.use_logfmt,
              enable_combine_overlap=enable_combine_overlap,
              seed=1,
              perf_quant_type=args.perf_quant_type,
              perf_quant_group_size=args.perf_quant_group_size,
              perf_warmups=args.perf_warmups,
              perf_tests=args.perf_tests)

    do_pressure_test = args.pressure_test
    for seed in range(int(100) if do_pressure_test else 0):
        if rank == 0:
            print(f'Testing with seed {seed} ...', flush=True)
        ref_hash = test_main(num_tokens,
                             hidden,
                             num_experts,
                             num_topk,
                             rank,
                             num_ranks,
                             group,
                             buffer,
                             use_logfmt=args.use_logfmt,
                             enable_combine_overlap=enable_combine_overlap,
                             seed=seed)
        for _ in range(20):
            assert test_main(num_tokens,
                             hidden,
                             num_experts,
                             num_topk,
                             rank,
                             num_ranks,
                             group,
                             buffer,
                             use_logfmt=args.use_logfmt,
                             enable_combine_overlap=enable_combine_overlap,
                             seed=seed) == ref_hash, f'Error: seed={seed}'

    # Destroy the buffer runtime and communication group
    buffer.destroy()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    # TODO: you may modify NUMA binding for less CPU overhead
    parser = argparse.ArgumentParser(description='Test low-latency EP kernels')

    group = parser.add_argument_group(title='extra distributed args')
    group.add_argument('--rank', default=-int(os.getenv('OMPI_COMM_WORLD_RANK', '0')), type=int,
                       help='node rank for distributed training')
    group.add_argument('--world-size', type=int, default=int(os.getenv('OMPI_COMM_WORLD_SIZE', '0')),
                       help='number of nodes for distributed training')
    group.add_argument('--local-rank', type=int, default=int(os.getenv('OMPI_COMM_WORLD_LOCAL_RANK', '0')),
                       help='local rank passed from distributed launcher.')
    group.add_argument('--dist-url',
                       help='Which master node url for distributed training.')

    parser.add_argument('--num-processes', type=int, default=8, help='Number of processes to spawn (default: 8)')
    parser.add_argument('--num-tokens', type=int, default=128, help='Number of tokens (default: 128)')
    parser.add_argument('--hidden', type=int, default=7168, help='Hidden dimension size (default: 7168)')
    parser.add_argument('--num-topk', type=int, default=8, help='Number of top-k experts (default: 8)')
    parser.add_argument('--num-experts', type=int, default=288, help='Number of experts (default: 288)')
    parser.add_argument('--perf-quant-type', type=int, default=2,
                        choices=(0, 1, 2, 3), help='Quant type used by the timed dispatch')
    parser.add_argument('--perf-quant-group-size', type=int, default=128,
                        choices=(0, 128), help='Quant group size used by the timed dispatch')
    parser.add_argument('--perf-warmups', type=int, default=50,
                        help='Warmup iterations before timing')
    parser.add_argument('--perf-tests', type=int, default=50,
                        help='Measured iterations per MPI lifetime')
    parser.add_argument('--allow-mnnvl', action="store_true", help='Allow MNNVL for communication')
    parser.add_argument('--disable-nvlink', action='store_true', help='Whether to disable NVLink for testing')
    parser.add_argument("--pressure-test", action='store_true', help='Whether to do pressure test')
    parser.add_argument("--shrink-test", action='store_true', help='Whether to simulate failure and test shrink mode')
    parser.add_argument('--use-logfmt', action='store_true', help='Whether to test LogFMT combine')
    parser.add_argument("--enable-combine-overlap", action='store_true', help='Enable GEMM-compute/communication overlap in the combine phase')

    args = parser.parse_args()

    if args.world_size > args.num_processes:
        test_loop(args.local_rank, args.num_processes, args)
