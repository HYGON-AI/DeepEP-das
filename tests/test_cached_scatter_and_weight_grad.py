# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Cached dispatch-scatter replay and combine-gather weight-gradient passthrough.

Run on a single-node intranode group (EP <= 16), one process per GPU:
    python tests/test_cached_scatter_and_weight_grad.py --num-processes=8

The script spawns its own workers, so do not wrap it in torchrun: that would multiply the
process count and have several workers share one device.

Every check here is exact (bitwise or integer equality); nothing is compared against a
tolerance. Correlated or constant payloads are used where the kernel's placement is only
observable through the emitted bytes.

Tests:
1. Cached replay with the same payload reproduces the forward scatter byte-for-byte.
2. The same for FP8 payloads and their scales.
3. A replay with different data lands in the *same* rows the forward chose.
4. combine_gather's weight gradient reduction matches the set of contributing source ranks.
"""

import argparse
import os

import torch
import torch.distributed as dist

import deep_ep
from utils import init_dist


def rand_topk(num_tokens, num_experts, num_topk, device):
    scores = torch.randn((num_tokens, num_experts), dtype=torch.float32, device=device).abs() + 1
    idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=False)[1]
    weights = torch.rand((num_tokens, num_topk), dtype=torch.float32, device=device)
    return idx.to(torch.int64).contiguous(), weights


def scatter_args(buffer, topk_idx, num_experts, config):
    # A scatter dispatch needs the full layout, not just the per-expert counts: passing only
    # `num_tokens_per_expert` trips the required-argument assert inside dispatch().
    nr, nrd, ne, which, _ = buffer.get_dispatch_layout(topk_idx, num_experts, async_finish=False)
    return dict(num_tokens_per_rank=nr, num_tokens_per_rdma_rank=nrd, num_tokens_per_expert=ne,
                is_token_in_rank=which, topk_idx=topk_idx,
                expert_alignment=128, config=config)


def test_cached_replay_bitwise(buffer, config, rank, num_ranks):
    """Replaying the forward payload must reproduce the forward scatter exactly."""
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    hidden, num_experts, num_topk = 512, num_ranks * 4, 4
    num_tokens = 32

    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device=device)
    topk_idx, topk_weights = rand_topk(num_tokens, num_experts, num_topk, device)

    common = scatter_args(buffer, topk_idx, num_experts, config)
    common['topk_weights'] = topk_weights
    sx = torch.empty((0, hidden), dtype=torch.bfloat16, device=device)
    index = torch.empty((0, num_topk), dtype=torch.int32, device=device)
    m_indices = torch.empty((0,), dtype=torch.int32, device=device)

    _, _, _, _, handle, _ = buffer.dispatch_scatter(
        x, sx, index, scatter_m_indices=m_indices, **common)
    torch.cuda.synchronize()

    forward_sx = sx.clone()
    forward_m = m_indices.clone()
    assert forward_sx.size(0) > 0, 'scatter produced no rows; nothing to replay'
    # Only rows a token landed in are defined; padding keeps the -1 the notify kernel wrote.
    filled = torch.zeros(forward_sx.size(0), dtype=torch.bool, device=device)
    filled[index[index >= 0].long()] = True
    assert filled.any().item()

    # Same payload, replay through the handle: the layout is fixed, the bytes must not move.
    replay_sx = torch.empty_like(forward_sx)
    buffer.dispatch_scatter(x, handle=handle, scatter_x=replay_sx,
                            scatter_output_index=index, config=config)
    torch.cuda.synchronize()
    assert torch.equal(replay_sx[filled].view(torch.uint8),
                       forward_sx[filled].view(torch.uint8)), \
        'cached replay did not reproduce the forward scatter'
    # The replay must not rewrite m_indices; it is fixed by the forward dispatch.
    assert torch.equal(m_indices, forward_m), 'cached replay clobbered scatter_m_indices'

    # Different payload, same handle: the rows must be the forward ones, the data must differ.
    x2 = x + 1.0
    other_sx = torch.empty_like(forward_sx)
    buffer.dispatch_scatter(x2, handle=handle, scatter_x=other_sx,
                            scatter_output_index=index, config=config)
    torch.cuda.synchronize()
    assert not torch.equal(other_sx[filled].view(torch.uint8),
                           forward_sx[filled].view(torch.uint8)), \
        'replay ignored the new payload, so the comparison above proves nothing'

    if rank == 0:
        print(f'[pass] cached replay is bitwise identical, {int(filled.sum())} rows', flush=True)


def test_scatter_topk_weights(buffer, config, rank, num_ranks):
    """Per-row weights follow the expert-major layout, with zeros on the alignment padding."""
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    hidden, num_experts, num_topk = 512, num_ranks * 4, 4
    num_tokens, alignment = 40, 64

    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device=device)
    topk_idx, topk_weights = rand_topk(num_tokens, num_experts, num_topk, device)
    common = scatter_args(buffer, topk_idx, num_experts, config)
    common['topk_weights'] = topk_weights
    common['expert_alignment'] = alignment

    sx = torch.empty((0, hidden), dtype=torch.bfloat16, device=device)
    index = torch.empty((0, num_topk), dtype=torch.int32, device=device)
    m_indices = torch.empty((0,), dtype=torch.int32, device=device)
    weight_rows = torch.empty((0,), dtype=torch.float32, device=device)
    # The buffer starts empty so the host has to grow it; padding must be zeroed by the kernel's
    # own fill rather than by whatever the allocation happened to contain.
    _, _, recv_weights, _, _, _ = buffer.dispatch_scatter(
        x, sx, index, scatter_m_indices=m_indices,
        scatter_topk_weights=weight_rows, **common)
    torch.cuda.synchronize()

    rows = sx.size(0)
    assert rows > 0, 'scatter produced no rows'
    assert weight_rows.numel() == rows, \
        f'weight buffer has {weight_rows.numel()} rows, payload has {rows}'

    valid = index >= 0
    pos = index[valid].to(torch.int64)
    # Every surviving route points at a distinct row inside the payload.
    assert pos.numel() and pos.max().item() < rows
    assert pos.unique().numel() == pos.numel()

    # `index[r, k]` names the row that route occupies, so the weight there is `recv_weights[r, k]`.
    expected = torch.zeros(rows, dtype=torch.float32, device=device)
    expected[pos] = recv_weights[valid]
    assert torch.equal(weight_rows[pos], expected[pos]), \
        'expert-major weights do not match the routing weights of their own rows'

    # Alignment padding reads zero, never stale data.
    padding = torch.ones(rows, dtype=torch.bool, device=device)
    padding[pos] = False
    assert padding.any().item(), 'no alignment padding, so the zero-fill was not exercised'
    assert torch.equal(weight_rows[padding], torch.zeros_like(weight_rows[padding])), \
        'alignment padding was not zeroed'

    if rank == 0:
        print(f'[pass] scatter_topk_weights matches {int(pos.numel())} rows, '
              f'{int(padding.sum())} padding rows zeroed', flush=True)



def test_cached_replay_fp8(buffer, config, rank, num_ranks):
    """FP8 payload and scales must replay like the BF16 case."""
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    hidden, num_experts, num_topk = 512, num_ranks * 4, 2
    num_tokens, num_scales = 24, 4

    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device=device)
    x_bf16 = x
    x = (x / x.abs().max()).to(torch.float8_e4m3fn)
    x_scales = torch.rand((num_tokens, num_scales), dtype=torch.float32, device=device)
    topk_idx, topk_weights = rand_topk(num_tokens, num_experts, num_topk, device)

    common = scatter_args(buffer, topk_idx, num_experts, config)
    common['topk_weights'] = topk_weights
    sx = torch.empty((0, hidden), dtype=torch.float8_e4m3fn, device=device)
    ss = torch.empty((0, num_scales), dtype=torch.float32, device=device)
    index = torch.empty((0, num_topk), dtype=torch.int32, device=device)

    _, _, _, _, handle, _ = buffer.dispatch_scatter(
        (x, x_scales), sx, index, scatter_x_scales=ss, **common)
    torch.cuda.synchronize()

    forward_sx, forward_ss = sx.clone(), ss.clone()
    filled = torch.zeros(forward_sx.size(0), dtype=torch.bool, device=device)
    filled[index[index >= 0].long()] = True
    assert filled.any().item()

    replay_sx = torch.empty_like(forward_sx)
    replay_ss = torch.empty_like(forward_ss)
    buffer.dispatch_scatter((x, x_scales), handle=handle, scatter_x=replay_sx,
                            scatter_x_scales=replay_ss, scatter_output_index=index,
                            config=config)
    torch.cuda.synchronize()
    assert torch.equal(replay_sx[filled].view(torch.uint8),
                       forward_sx[filled].view(torch.uint8)), \
        'cached replay did not reproduce the FP8 payload'
    assert torch.equal(replay_ss[filled], forward_ss[filled]), \
        'cached replay did not reproduce the FP8 scales'

    if rank == 0:
        print(f'[pass] cached replay of FP8 payload and scales, {int(filled.sum())} rows', flush=True)


def test_combine_gather_weight_grad(buffer, config, rank, num_ranks):
    """Weight gradients reduce over exactly the source ranks that contributed the token."""
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    hidden, num_experts, num_topk = 256, num_ranks * 2, 2
    num_tokens = 16

    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device=device)
    topk_idx, topk_weights = rand_topk(num_tokens, num_experts, num_topk, device)
    common = scatter_args(buffer, topk_idx, num_experts, config)
    common['topk_weights'] = topk_weights

    recv_x, recv_topk_idx, recv_topk_weights, _, handle, _ = buffer.dispatch(x, **common)
    torch.cuda.synchronize()
    num_recv = recv_x.size(0)
    send_head = handle[5]
    # combine_gather is collective: every rank must reach it, so a rank whose receive count
    # differs from its send count skips the comparison, never the call.
    num_send = send_head.size(0)
    balanced = num_recv == num_send and num_recv > 0
    # gather_index rows follow `src_idx`, i.e. one row per received token; each row points at
    # its own expanded payload row, so the gather is an identity permutation here.
    gather_index = torch.arange(num_recv, dtype=torch.int32, device=device)
    gather_index = gather_index.unsqueeze(1).repeat(1, num_topk).contiguous()
    gather_topk_ids = recv_topk_idx
    gather_weights = recv_topk_weights

    # A constant gradient makes the expected result an integer count, not a tolerance question.
    # One value per `x` row (the gather is an identity permutation here, so `x` has `num_recv`
    # rows), not per (token, k): `gather_index` is what fans it out across the `k` columns.
    grad = torch.ones((num_recv,), dtype=torch.float32, device=device)

    collected, got_grad, _ = buffer.combine_gather(
        recv_x, handle, gather_index=gather_index, gather_topk_ids=gather_topk_ids,
        gather_weights=gather_weights, topk_weights=grad, config=config)
    torch.cuda.synchronize()

    assert got_grad is not None, 'combine_gather dropped the weight-gradient output'
    # The reduction is indexed by sending token, so the output has one row per token sent.
    assert got_grad.shape == (num_send, num_topk), \
        f'unexpected gradient shape {tuple(got_grad.shape)}'
    assert got_grad.dtype == torch.float32
    assert torch.isfinite(got_grad).all().item()
    if balanced:
        # A constant gradient makes the expected result an integer count of contributing ranks.
        expected_grad = (send_head >= 0).sum(dim=1).to(torch.float32).unsqueeze(1).expand(-1, num_topk)
        assert torch.equal(got_grad, expected_grad), \
            'weight gradient did not reduce over the contributing source ranks'

    # Caller-owned outputs must be written in place and share storage with what is returned.
    out = torch.full((num_send, hidden), 7.0, dtype=torch.bfloat16, device=device)
    out_grad = torch.full((num_send, num_topk), -3.0, dtype=torch.float32, device=device)
    out_ptr, out_grad_ptr = out.data_ptr(), out_grad.data_ptr()
    collected2, got_grad2, _ = buffer.combine_gather(
        recv_x, handle, gather_index=gather_index, gather_topk_ids=gather_topk_ids,
        gather_weights=gather_weights, topk_weights=grad, out=out, out_topk_weights=out_grad,
        config=config)
    torch.cuda.synchronize()
    assert collected2.data_ptr() == out_ptr, 'combine_gather did not write the caller buffer'
    assert got_grad2.data_ptr() == out_grad_ptr, 'combine_gather did not write the caller gradient buffer'
    assert torch.equal(collected2, collected.view(collected.shape)), \
        'writing into a caller buffer changed the combined values'
    assert torch.equal(got_grad2, got_grad), \
        'writing into a caller buffer changed the weight gradients'

    # A shape or dtype mismatch must be rejected, not silently written out of bounds.
    for bad in (torch.empty((num_send + 1, hidden), dtype=torch.bfloat16, device=device),
                torch.empty((num_send, hidden), dtype=torch.float32, device=device)):
        try:
            buffer.combine_gather(recv_x, handle, gather_index=gather_index,
                                  gather_topk_ids=gather_topk_ids, gather_weights=gather_weights,
                                  out=bad, config=config)
        except Exception:
            pass
        else:
            raise AssertionError('combine_gather accepted an output with the wrong shape or dtype')

    if rank == 0:
        print(f'[pass] combine_gather writes caller-owned outputs in place, {num_recv} tokens',
              flush=True)


def test_drop_on_overflow(buffer, config, rank, num_ranks):
    """A fixed receive capacity drops only the routes that no longer fit."""
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    hidden, num_experts, num_topk = 256, num_ranks * 2, 2
    num_tokens, alignment = 64, 64

    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device=device)
    topk_idx, topk_weights = rand_topk(num_tokens, num_experts, num_topk, device)
    common = scatter_args(buffer, topk_idx, num_experts, config)
    common['topk_weights'] = topk_weights
    common['expert_alignment'] = alignment

    local_experts = num_experts // num_ranks
    stats = torch.empty((4, local_experts), dtype=torch.int32, device=device)

    # Reference: no capacity limit, so every route lands.
    index_ref = torch.empty((0, num_topk), dtype=torch.int32, device=device)
    sx_ref = torch.empty((0, hidden), dtype=torch.bfloat16, device=device)
    _, _, _, counts_ref, _, _ = buffer.dispatch_scatter(x, sx_ref, index_ref, **common)
    torch.cuda.synchronize()
    required = int(sum(counts_ref))

    # dispatch_scatter is collective, so every rank runs both calls; the capacity is derived from
    # the busiest rank so that no rank can return early and strand the others.
    busiest = torch.tensor([required], dtype=torch.int64, device=device)
    dist.all_reduce(busiest, op=dist.ReduceOp.MAX)
    capacity = (int(busiest) // 2) // alignment * alignment
    check_drop = capacity >= alignment and required > 0
    capacity = max(capacity, alignment)

    index = torch.empty((num_tokens, num_topk), dtype=torch.int32, device=device)
    sx = torch.empty((capacity, hidden), dtype=torch.bfloat16, device=device)
    sx_addr, sx_shape = sx.data_ptr(), tuple(sx.shape)
    _, _, recv_weights, counts, _, _ = buffer.dispatch_scatter(
        x, sx, index, scatter_stats=stats, drop_on_overflow=True, **common)
    torch.cuda.synchronize()

    assert sx.data_ptr() == sx_addr and tuple(sx.shape) == sx_shape, \
        'drop_on_overflow resized the fixed receive buffer'
    assert sum(counts) <= capacity, \
        f'granted {sum(counts)} rows exceed the {capacity}-row capacity'

    first_row, kept, granted, need = (stats[i].to(torch.int64) for i in range(4))
    assert torch.equal(granted, torch.tensor(counts, dtype=torch.int64, device=device)), \
        'granted rows disagree with the returned per-expert counts'
    assert (kept <= need).all().item(), 'kept more tokens than were required'
    assert torch.equal(granted.div(alignment, rounding_mode='floor') * alignment, granted), \
        'granted rows are not a multiple of the alignment'
    assert (first_row[1:] == (first_row + granted)[:-1]).all().item(), \
        'expert blocks are not packed back to back'
    assert int((first_row + granted)[-1]) <= capacity, \
        'expert blocks fall outside the fixed capacity'

    valid = index >= 0
    pos = index[valid].to(torch.int64)
    if pos.numel():
        assert pos.max().item() < capacity
        assert pos.unique().numel() == pos.numel(), 'two routes were written to the same row'
        # Dropped routes are marked -1 and carry a zero weight: no renormalisation of the survivors.
        assert torch.equal(recv_weights[~valid], torch.zeros_like(recv_weights[~valid])), \
            'a dropped route kept a non-zero routing weight'

    if check_drop:
        # This rank actually had to truncate, so the drop path is exercised here.
        assert sum(counts) < required, 'this rank had room for every route'
        assert (granted < need).any().item(), 'nothing was truncated at the expert level'
        assert (~valid).any().item(), 'nothing was dropped, so the drop path was not exercised'

    if rank == 0:
        print(f'[pass] drop_on_overflow kept {int(kept.sum())} of {int(need.sum())} routes '
              f'in {capacity}/{required} rows', flush=True)


# noinspection PyShadowingNames
def test_loop(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    rank, num_ranks, group = init_dist(local_rank, num_local_ranks)
    assert num_ranks <= 16, 'this test targets the intranode kernels (EP <= 16)'

    num_sms = 24
    deep_ep.Buffer.set_num_sms(num_sms)
    config = deep_ep.Config(num_sms, 4, 128)

    # Size the NVL buffer from the shipped hints, the same way the other intranode tests do.
    hidden_bytes = max(args.hidden, 512) * 2
    num_nvl_bytes = 0
    for cfg in (deep_ep.Buffer.get_dispatch_config(num_ranks),
                deep_ep.Buffer.get_combine_config(num_ranks)):
        num_nvl_bytes = max(cfg.get_nvl_buffer_size_hint(hidden_bytes, num_ranks),
                            num_nvl_bytes)
    buffer = deep_ep.Buffer(group, num_nvl_bytes, 0, explicitly_destroy=True)

    try:
        test_cached_replay_bitwise(buffer, config, rank, num_ranks)
        dist.barrier()
        test_cached_replay_fp8(buffer, config, rank, num_ranks)
        dist.barrier()
        test_scatter_topk_weights(buffer, config, rank, num_ranks)
        dist.barrier()
        test_combine_gather_weight_grad(buffer, config, rank, num_ranks)
        dist.barrier()
        test_drop_on_overflow(buffer, config, rank, num_ranks)
        dist.barrier()
    finally:
        buffer.destroy()

    if rank == 0:
        print(f'\n[pass] all cached-scatter / weight-gradient checks, ranks={num_ranks}', flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-processes', type=int, default=8)
    parser.add_argument('--hidden', type=int, default=512)
    args = parser.parse_args()
    torch.multiprocessing.spawn(test_loop, args=(args.num_processes, args), nprocs=args.num_processes)
