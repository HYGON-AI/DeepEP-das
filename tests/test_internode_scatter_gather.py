# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""BF16 fused dispatch_scatter and combine_gather vs. the unfused DeepEP + SGLang baseline.

Use the SHCA environment (including the correct NIC topology) on each allocated node:
  PYTHONPATH=.:$PYTHONPATH torchrun --nnodes=2 --node-rank=$NODE_RANK --master-addr=$MASTER_ADDR \
      --master-port=$MASTER_PORT --nproc-per-node=8 tests/test_internode_scatter_gather.py
Local wiring check only (not an RDMA baseline):
  PYTHONPATH=.:$PYTHONPATH torchrun --standalone --nproc-per-node=2 tests/test_internode_scatter_gather.py --intranode-smoke
"""
import argparse
import os

import torch
import torch.distributed as dist

import deep_ep


ALIGNMENT = 256  # SGLang ep_scatter_no_scale requires a multiple of 256 rows.


def payload(rows, hidden):
    # Encode the global source row into the feature signs, without BF16 rounding.
    bits = torch.arange(31, device=rows.device)
    signs = (((rows[:, None] >> bits) & 1) * 2 - 1).bfloat16()
    return signs.repeat(1, (hidden + 30) // 31)[:, :hidden].contiguous()


def weights(rows, k):
    return ((rows[:, None] + torch.arange(k, device=rows.device)) % k + 1).float() / 32


def check_dispatch(x, ids, w, counts, all_ids, rank, local_experts):
    # Dispatch preserves source rank and token order, with one copy per destination rank.
    local = all_ids - rank * local_experts
    local.masked_fill_((local < 0) | (local >= local_experts), -1)
    rows = (local >= 0).any(dim=1).nonzero().flatten()
    expected = local[rows]
    torch.testing.assert_close(ids, expected, rtol=0, atol=0)
    torch.testing.assert_close(x, payload(rows, x.size(1)), rtol=0, atol=0)
    torch.testing.assert_close(w, weights(rows, ids.size(1)).masked_fill(expected < 0, 0), rtol=0, atol=0)
    raw = torch.bincount(expected[expected >= 0], minlength=local_experts)
    assert counts == (((raw + ALIGNMENT - 1) // ALIGNMENT) * ALIGNMENT).tolist()
    return raw


def check_scatter(x, ids, expanded, index, counts, raw):
    # Expert-local atomic placement is unordered. Check the set of occupied rows, not their order.
    valid = ids >= 0
    assert (index[~valid] == -1).all().item(), 'scatter overwrote a masked slot'
    positions = index[valid].long()
    starts = counts.cumsum(0) - counts
    expert = ids[valid]
    assert ((positions >= starts[expert]) & (positions < (starts + raw)[expert])).all().item()
    assert positions.unique().numel() == positions.numel()
    src = valid.nonzero()[:, 0]
    torch.testing.assert_close(expanded[positions], x[src], rtol=0, atol=0)


def benchmark(step, iters, rank, mode, fused=False):
    for _ in range(5):
        step(None)
    events = [[torch.cuda.Event(enable_timing=True) for _ in range(3 if fused else 5)] for _ in range(iters)]
    torch.cuda.synchronize()
    dist.barrier(device_ids=[torch.cuda.current_device()])
    for marks in events:
        step(marks)
    torch.cuda.synchronize()
    # Measure pairs and the full chain directly, then take the slowest rank per sample.
    spans = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 2), (2, 4), (0, 4)]
    names = ['dispatch', 'scatter', 'gather', 'combine', 'dispatch+scatter', 'gather+combine', 'total']
    if fused:
        spans = [(0, 1), (1, 2), (0, 2)]
        names = ['dispatch_scatter', 'combine_gather', 'fused total']
    us = torch.tensor([[m[a].elapsed_time(m[b]) * 1000 for a, b in spans] for m in events],
                      device='cuda', dtype=torch.float32)
    dist.all_reduce(us, op=dist.ReduceOp.MAX)
    if rank == 0:
        label = 'fused' if fused else 'unfused (scatter includes counts H2D)'
        print(f'[{mode}] {label} max-rank latency, us; warmup=5 iters={iters}; fixed layout, no GEMM', flush=True)
        for name, samples in zip(names, us.cpu().T):
            print(f'{name:>18}  p50={samples.quantile(0.5):9.2f}  p95={samples.quantile(0.95):9.2f}', flush=True)


def run(args, buffer, mode):
    import sglang
    from sglang.srt.layers.moe.ep_moe.kernels import ep_gather
    try:
        from sglang.srt.layers.moe.ep_moe.kernels import ep_scatter_no_scale
    except ImportError:
        # Upstream 0.5.12 merged the BF16 path into ep_scatter. None scales select
        # exactly the non-FP8 reference path used by ep_scatter_no_scale.
        from sglang.srt.layers.moe.ep_moe.kernels import ep_scatter

        def ep_scatter_no_scale(data, local_ids, sizes, offsets, output, m_indices, index):
            return ep_scatter(data, None, local_ids, sizes, offsets, output, None, m_indices, index)

    rank, world = dist.get_rank(), dist.get_world_size()
    n, h, k, experts = args.num_tokens, args.hidden, args.num_topk, args.num_experts
    local_experts = experts // world
    torch.manual_seed(42 + rank)
    rows = torch.arange(n, device='cuda') + rank * n
    x = payload(rows, h)
    topk = torch.rand((n, experts), device='cuda').topk(k, dim=1).indices
    topk_weights = weights(rows, k)
    if args.mask_routes:
        # Include masked routes and tokens with no valid route. Their indices must stay -1 and
        # both forward weights and returned routing-weight gradients must remain zero.
        masked = (rows[:, None] + torch.arange(k, device='cuda')) % 5 == 0
        masked |= (rows % 29 == 0)[:, None]
        topk.masked_fill_(masked, -1)
        topk_weights.masked_fill_(masked, 0)
    all_ids = topk.new_empty((world * n, k))
    dist.all_gather_into_tensor(all_ids, topk)
    nr, nrd, ne, mask, _ = buffer.get_dispatch_layout(topk, experts)
    dispatch_args = dict(x=x, num_tokens_per_rank=nr, num_tokens_per_rdma_rank=nrd,
                         num_tokens_per_expert=ne, is_token_in_rank=mask, topk_idx=topk,
                         topk_weights=topk_weights, expert_alignment=ALIGNMENT)
    rx, ids, w, counts, handle, _ = buffer.dispatch(**dispatch_args)
    raw = check_dispatch(rx, ids, w, counts, all_ids, rank, local_experts)
    expanded = x.new_zeros((sum(counts), h))
    # SGLang 0.5.12 takes this argument but its BF16 group-GEMM path does not fill it.
    m_indices = ids.new_empty(sum(counts), dtype=torch.int32)
    offsets = ids.new_empty(local_experts, dtype=torch.int32)
    index = torch.full_like(ids, -1, dtype=torch.int32)
    gathered = torch.empty_like(rx)

    def scatter(data, local_ids, sizes):
        # Count upload is part of the non-fused path, including in timed iterations.
        sizes_gpu = torch.tensor(sizes, dtype=torch.int32, device='cuda')
        if data.size(0):
            ep_scatter_no_scale(data, local_ids, sizes_gpu, offsets, expanded, m_indices, index)
        return sizes_gpu

    sizes = scatter(rx, ids, counts)
    check_scatter(rx, ids, expanded, index, sizes, raw)
    # Distinguish expert contributions. Signed unit inputs and K <= 8 keep all partial
    # sums exactly representable in BF16: numerator <= 7 * (1 + ... + 8) = 252.
    base = rank * local_experts
    factors = (torch.arange(local_experts, device='cuda') + base) % 7 + 1
    scale = factors.repeat_interleave(sizes.long(), output_size=sum(counts))[:, None].bfloat16()
    expanded.mul_(scale)
    if rx.size(0):
        ep_gather(expanded, ids, w, index, gathered)
    expected = rx * ((((ids + base) % 7 + 1) * w).sum(1, keepdim=True)).bfloat16()
    torch.testing.assert_close(gathered, expected, rtol=0, atol=0)
    combined, _, _ = buffer.combine(gathered, handle)
    expected = x * (((topk % 7 + 1) * topk_weights).sum(1, keepdim=True)).bfloat16()
    torch.testing.assert_close(combined, expected, rtol=0, atol=0)

    # Start with zero capacity to exercise notification-driven resizing, then reuse for timing.
    sx = x.new_empty((0, h))
    si = index.new_empty((0, k))
    sm = index.new_empty(0)
    sw = w.new_empty(0)
    _, fi, fw, fc, fh, event = buffer.dispatch_scatter(
        scatter_x=sx, scatter_output_index=si, scatter_m_indices=sm, scatter_topk_weights=sw,
        async_finish=True, **dispatch_args)
    event.current_stream_wait()
    assert fc == counts and sx.shape == expanded.shape and si.shape == ids.shape
    torch.testing.assert_close(fi, ids, rtol=0, atol=0)
    torch.testing.assert_close(fw, w, rtol=0, atol=0)
    check_scatter(rx, fi, sx, si, sizes, raw)
    valid = fi >= 0
    pos = si[valid].long()
    expected_m = torch.full_like(m_indices, -1)
    expected_m[pos] = fi[valid].int()
    expected_w = w.new_zeros(sum(counts))
    expected_w[pos] = fw[valid]
    torch.testing.assert_close(sm, expected_m, rtol=0, atol=0)
    torch.testing.assert_close(sw, expected_w, rtol=0, atol=0)

    # Cached dispatch carries a new payload but no routing tensors. Replaying into the same
    # buffer avoids another full expert-major allocation at the default multi-GB test size.
    forward_index, forward_m, forward_w = si.clone(), sm.clone(), sw.clone()

    def check_cached_replay(data, expected):
        _, replay_ids, replay_w, replay_counts, replay_handle, replay_event = buffer.dispatch_scatter(
            x=data, handle=fh, scatter_x=sx, scatter_output_index=si, async_finish=True)
        replay_event.current_stream_wait()
        assert replay_ids is None and replay_w is None
        assert replay_counts is None and replay_handle is None
        check_scatter(expected, fi, sx, si, sizes, raw)
        torch.testing.assert_close(si, forward_index, rtol=0, atol=0)
        torch.testing.assert_close(sm, forward_m, rtol=0, atol=0)
        torch.testing.assert_close(sw, forward_w, rtol=0, atol=0)

    # Clear the payload to prove that the same-payload replay writes every selected row.
    sx.zero_()
    check_cached_replay(x, rx)
    # A different payload must land in exactly the same rows without changing any metadata.
    rx.neg_()
    check_cached_replay(-x, rx)
    # Restore the forward expert input for the gather/combine checks below.
    rx.neg_()
    check_cached_replay(x, rx)

    sx.mul_(scale)
    # The backward routing-weight gradient is expert-major after the fused dispatch.
    # Convert it to the ordinary route-major layout for the unfused combine reference.
    scatter_grad = torch.arange(sx.size(0), device='cuda', dtype=torch.float32) / 17 + rank
    route_grad = torch.zeros_like(fw)
    valid = fi >= 0
    route_grad[valid] = scatter_grad[si[valid].long()]
    _, expected_grad, _ = buffer.combine(gathered, handle, topk_weights=route_grad)
    assert expected_grad is not None
    out = torch.full_like(combined, 17)
    out_grad = torch.full_like(expected_grad, -3)
    fused, grad, event = buffer.combine_gather(
        sx, fh, si, fi, fw, topk_weights=scatter_grad, out=out, out_topk_weights=out_grad,
        async_finish=True
    )
    event.current_stream_wait()
    assert fused.data_ptr() == out.data_ptr(), 'internode combine_gather allocated a new output'
    assert grad is not None and grad.data_ptr() == out_grad.data_ptr(), \
        'internode combine_gather allocated a new weight-gradient output'
    assert grad.shape == (n, k) and grad.dtype == torch.float32
    torch.testing.assert_close(fused, combined, rtol=0, atol=0)
    torch.testing.assert_close(grad, expected_grad, rtol=0, atol=0)
    assert (grad[topk < 0] == 0).all().item(), 'masked routes returned a non-zero weight gradient'

    # A caller may provide only the activation output, without requesting weight gradients.
    # This second collective also verifies that caller outputs work on a reused handle.
    out_only = torch.full_like(combined, -11)
    fused2, grad2, event2 = buffer.combine_gather(
        sx, fh, si, fi, fw, out=out_only, async_finish=True)
    event2.current_stream_wait()
    assert fused2.data_ptr() == out_only.data_ptr() and grad2 is None
    torch.testing.assert_close(fused2, combined, rtol=0, atol=0)

    # Invalid caller buffers must be rejected before any collective kernel is launched.
    bad_outputs = (
        torch.empty((n + 1, h), dtype=sx.dtype, device='cuda'),
        torch.empty((n, h), dtype=torch.float32, device='cuda'),
        torch.empty((n, 2 * h), dtype=sx.dtype, device='cuda')[:, ::2],
    )
    for bad in bad_outputs:
        try:
            buffer.combine_gather(sx, fh, si, fi, fw, out=bad)
        except (RuntimeError, ValueError):
            pass
        else:
            raise AssertionError('internode combine_gather accepted an invalid output buffer')
    try:
        buffer.combine_gather(sx, fh, si, fi, fw, topk_weights=scatter_grad,
                              out_topk_weights=torch.empty((n, k + 1), dtype=torch.float32,
                                                           device='cuda'))
    except (RuntimeError, ValueError):
        pass
    else:
        raise AssertionError('internode combine_gather accepted an invalid gradient buffer')

    stats = [None] * world
    dist.all_gather_object(stats, (rx.size(0), raw.sum().item(), sum(counts)))
    if rank == 0:
        print(f'[{mode}] PASS unfused vs fused EP={world} N={n} H={h} K={k} E={experts} alignment={ALIGNMENT} '
              f'sms={buffer.num_sms} sglang={sglang.__version__} seed=42+rank', flush=True)
        print(f'per rank (received, routes, padded): {stats}', flush=True)

    def step(marks):
        if marks:
            marks[0].record()
        data, local_ids, local_w, sizes, token_handle, _ = buffer.dispatch(**dispatch_args)
        if marks:
            marks[1].record()
        scatter(data, local_ids, sizes)
        if marks:
            marks[2].record()
        if data.size(0):
            ep_gather(expanded, local_ids, local_w, index, gathered)
        if marks:
            marks[3].record()
        buffer.combine(gathered, token_handle)
        if marks:
            marks[4].record()

    def fused_step(marks):
        if marks:
            marks[0].record()
        _, local_ids, local_w, _, token_handle, _ = buffer.dispatch_scatter(
            scatter_x=sx, scatter_output_index=si, **dispatch_args)
        if marks:
            marks[1].record()
        buffer.combine_gather(sx, token_handle, si, local_ids, local_w)
        if marks:
            marks[2].record()

    if not args.skip_benchmark:
        benchmark(step, args.iters, rank, mode)
        benchmark(fused_step, args.iters, rank, mode, fused=True)


def run_overflow(args, buffer, mode):
    """Fixed-capacity internode scatter, cached replay, and gather forward/backward."""
    rank, world = dist.get_rank(), dist.get_world_size()
    n, h, k, experts = args.num_tokens, args.hidden, args.num_topk, args.num_experts
    local_experts = experts // world
    torch.manual_seed(42 + rank)
    rows = torch.arange(n, device='cuda') + rank * n
    x = payload(rows, h)
    topk = torch.rand((n, experts), device='cuda').topk(k, dim=1).indices
    topk_weights = weights(rows, k)
    if args.mask_routes:
        masked = (rows[:, None] + torch.arange(k, device='cuda')) % 5 == 0
        masked |= (rows % 29 == 0)[:, None]
        topk.masked_fill_(masked, -1)
        topk_weights.masked_fill_(masked, 0)
    all_ids = topk.new_empty((world * n, k))
    dist.all_gather_into_tensor(all_ids, topk)
    nr, nrd, ne, token_mask, _ = buffer.get_dispatch_layout(topk, experts)
    dispatch_args = dict(x=x, num_tokens_per_rank=nr, num_tokens_per_rdma_rank=nrd,
                         num_tokens_per_expert=ne, is_token_in_rank=token_mask, topk_idx=topk,
                         topk_weights=topk_weights, expert_alignment=ALIGNMENT)

    local = all_ids - rank * local_experts
    local.masked_fill_((local < 0) | (local >= local_experts), -1)
    recv_rows = (local >= 0).any(dim=1).nonzero().flatten()
    expected_ids = local[recv_rows]
    raw = torch.bincount(expected_ids[expected_ids >= 0], minlength=local_experts)
    required = (((raw + ALIGNMENT - 1) // ALIGNMENT) * ALIGNMENT).cpu().tolist()
    required_total = sum(required)
    busiest = torch.tensor([required_total], dtype=torch.int64, device='cuda')
    dist.all_reduce(busiest, op=dist.ReduceOp.MAX)
    # Use the same capacity on every rank. It need not itself be aligned: the final partial block
    # still has to contain a whole number of aligned rows and leave only a tail unused.
    capacity = max(ALIGNMENT, int(busiest) // 2)

    sx = x.new_full((capacity, h), 13)
    si = torch.empty((0, k), dtype=torch.int32, device='cuda')
    sm = torch.full((capacity,), 19, dtype=torch.int32, device='cuda')
    sw = torch.full((capacity,), -5, dtype=torch.float32, device='cuda')
    stats = torch.full((4, local_experts), -7, dtype=torch.int32, device='cuda')
    addresses = (sx.data_ptr(), sm.data_ptr(), sw.data_ptr(), stats.data_ptr())
    shapes = (tuple(sx.shape), tuple(sm.shape), tuple(sw.shape), tuple(stats.shape))
    _, fi, fw, counts, handle, event = buffer.dispatch_scatter(
        scatter_x=sx, scatter_output_index=si, scatter_m_indices=sm, scatter_topk_weights=sw,
        drop_on_overflow=True, scatter_stats=stats, async_finish=True, **dispatch_args)
    event.current_stream_wait()
    assert addresses == (sx.data_ptr(), sm.data_ptr(), sw.data_ptr(), stats.data_ptr())
    assert shapes == (tuple(sx.shape), tuple(sm.shape), tuple(sw.shape), tuple(stats.shape))
    assert si.shape == expected_ids.shape

    starts, kept, granted = [], [], []
    acc = 0
    for raw_count, need in zip(raw.cpu().tolist(), required):
        remaining = capacity - acc
        grant = need if acc + need <= capacity else max(0, remaining // ALIGNMENT * ALIGNMENT)
        starts.append(acc)
        kept.append(min(raw_count, grant))
        granted.append(grant)
        acc += grant
    assert counts == granted and acc <= capacity
    expected_stats = torch.tensor([starts, kept, granted, required],
                                  dtype=torch.int32, device='cuda')
    torch.testing.assert_close(stats, expected_stats, rtol=0, atol=0)
    torch.testing.assert_close(fi, expected_ids, rtol=0, atol=0)
    expected_fw = weights(recv_rows, k).masked_fill((expected_ids < 0) | (si < 0), 0)
    torch.testing.assert_close(fw, expected_fw, rtol=0, atol=0)
    assert (si[expected_ids < 0] == -1).all().item()

    valid = (expected_ids >= 0) & (si >= 0)
    pos = si[valid].long()
    experts_valid = expected_ids[valid]
    assert pos.unique().numel() == pos.numel(), 'overflow routes claimed a duplicate row'
    if pos.numel():
        assert int(pos.min()) >= 0 and int(pos.max()) < capacity
        starts_gpu = stats[0].long()
        limits_gpu = starts_gpu + stats[1].long()
        assert ((pos >= starts_gpu[experts_valid]) &
                (pos < limits_gpu[experts_valid])).all().item()
    actual_kept = torch.bincount(experts_valid, minlength=local_experts)
    torch.testing.assert_close(actual_kept, stats[1].long(), rtol=0, atol=0)
    route_tokens = valid.nonzero()[:, 0]
    source_payload = payload(recv_rows, h)
    torch.testing.assert_close(sx[pos], source_payload[route_tokens], rtol=0, atol=0)
    expected_m = torch.full_like(sm, -1)
    expected_m[pos] = experts_valid.int()
    expected_sw = torch.zeros_like(sw)
    expected_sw[pos] = fw[valid]
    torch.testing.assert_close(sm, expected_m, rtol=0, atol=0)
    torch.testing.assert_close(sw, expected_sw, rtol=0, atol=0)
    dropped = (expected_ids >= 0) & (si < 0)
    assert (fw[dropped] == 0).all().item()
    drop_total = torch.tensor([int(dropped.sum())], dtype=torch.int64, device='cuda')
    dist.all_reduce(drop_total)
    assert int(drop_total) > 0, 'the selected capacity did not exercise any dropped route'

    # Replay with the overflow arguments present: only payload rows may change. In particular,
    # dropped indices, per-row metadata and the forward allocation statistics stay untouched.
    forward_index, forward_m = si.clone(), sm.clone()
    forward_w, forward_stats = sw.clone(), stats.clone()

    def replay(data, sign):
        _, replay_ids, replay_w, replay_counts, replay_handle, replay_event = buffer.dispatch_scatter(
            x=data, handle=handle, scatter_x=sx, scatter_output_index=si,
            drop_on_overflow=True, scatter_stats=stats, async_finish=True)
        replay_event.current_stream_wait()
        assert replay_ids is None and replay_w is None
        assert replay_counts is None and replay_handle is None
        torch.testing.assert_close(si, forward_index, rtol=0, atol=0)
        torch.testing.assert_close(sm, forward_m, rtol=0, atol=0)
        torch.testing.assert_close(sw, forward_w, rtol=0, atol=0)
        torch.testing.assert_close(stats, forward_stats, rtol=0, atol=0)
        torch.testing.assert_close(sx[pos], sign * source_payload[route_tokens], rtol=0, atol=0)

    sx.zero_()
    replay(-x, -1)
    replay(x, 1)

    # Distinguish experts and give every expert-major row a non-constant weight gradient.
    factors = (torch.arange(local_experts, device='cuda') + rank * local_experts) % 7 + 1
    for expert, (start, grant) in enumerate(zip(starts, granted)):
        if grant:
            sx[start:start + grant].mul_(factors[expert])
    scatter_grad = torch.arange(capacity, device='cuda', dtype=torch.float32) / 17 + rank

    # Every destination decides drops independently. Gather its route-major indices to construct
    # the source-side reference without assuming that an overflowing rank keeps any fixed order.
    all_indices = [None] * world
    dist.all_gather_object(all_indices, si.cpu())
    source_global_rows = rows
    expected_scale = torch.zeros((n, k), dtype=torch.float32, device='cuda')
    expected_grad = torch.zeros_like(expected_scale)
    source_keep = torch.zeros((n, k), dtype=torch.bool, device='cuda')
    lanes = torch.arange(k, device='cuda')
    global_factors = topk.clamp_min(0) % 7 + 1
    for dest in range(world):
        dest_local = all_ids - dest * local_experts
        dest_local.masked_fill_((dest_local < 0) | (dest_local >= local_experts), -1)
        dest_rows = (dest_local >= 0).any(dim=1).nonzero().flatten()
        pos_map = torch.full((world * n,), -1, dtype=torch.int64, device='cuda')
        pos_map[dest_rows] = torch.arange(dest_rows.numel(), device='cuda')
        recv_pos = pos_map[source_global_rows]
        dest_index = all_indices[dest].to(device='cuda')
        dest_pos = dest_index[recv_pos.clamp_min(0)]
        route_mask = (topk >= 0) & (topk.div(local_experts, rounding_mode='floor') == dest)
        keep = route_mask & (recv_pos[:, None] >= 0) & (dest_pos >= 0)
        source_keep |= keep
        expected_scale += torch.where(keep, global_factors * topk_weights, 0)
        dest_grad = torch.arange(capacity, device='cuda', dtype=torch.float32) / 17 + dest
        expected_grad += torch.where(keep, dest_grad[dest_pos.clamp_min(0)], 0)

    out = torch.full_like(x, 17)
    out_grad = torch.full_like(topk_weights, -3)
    combined, grad, event = buffer.combine_gather(
        sx, handle, si, fi, fw, topk_weights=scatter_grad,
        out=out, out_topk_weights=out_grad, async_finish=True)
    event.current_stream_wait()
    assert combined.data_ptr() == out.data_ptr() and grad.data_ptr() == out_grad.data_ptr()
    expected = x * expected_scale.sum(1, keepdim=True).bfloat16()
    torch.testing.assert_close(combined, expected, rtol=0, atol=0)
    torch.testing.assert_close(grad, expected_grad, rtol=0, atol=0)
    assert (grad[~source_keep] == 0).all().item(), 'a dropped route returned a weight gradient'

    # Enabling overflow with sufficient room must keep every valid route. Omitting m_indices and
    # per-row weights here also covers the optional-metadata form of the fixed-capacity API.
    room = x.new_empty((required_total, h))
    room_index = torch.empty((0, k), dtype=torch.int32, device='cuda')
    room_stats = torch.empty_like(stats)
    room_addr = room.data_ptr()
    _, room_ids, room_w, room_counts, _, event = buffer.dispatch_scatter(
        scatter_x=room, scatter_output_index=room_index, drop_on_overflow=True,
        scatter_stats=room_stats, async_finish=True, **dispatch_args)
    event.current_stream_wait()
    assert room.data_ptr() == room_addr and room.shape == (required_total, h)
    assert room_counts == required
    room_starts = torch.tensor(required, dtype=torch.int32, device='cuda').cumsum(
        0, dtype=torch.int32) - torch.tensor(required, dtype=torch.int32, device='cuda')
    torch.testing.assert_close(
        room_stats, torch.stack((room_starts, raw.int(), room_starts.new_tensor(required),
                                 room_starts.new_tensor(required))), rtol=0, atol=0)
    torch.testing.assert_close(room_ids, expected_ids, rtol=0, atol=0)
    expected_room_w = weights(recv_rows, k).masked_fill(expected_ids < 0, 0)
    torch.testing.assert_close(room_w, expected_room_w, rtol=0, atol=0)
    room_valid = expected_ids >= 0
    assert (room_index[room_valid] >= 0).all().item(), 'sufficient capacity dropped a valid route'
    room_pos = room_index[room_valid].long()
    assert room_pos.unique().numel() == room_pos.numel()
    torch.testing.assert_close(room[room_pos], source_payload[room_valid.nonzero()[:, 0]],
                               rtol=0, atol=0)

    summary = [None] * world
    dist.all_gather_object(summary, (required_total, acc, int(dropped.sum()), int(valid.sum())))
    if rank == 0:
        print(f'[{mode} OVERFLOW] PASS EP={world} N={n} H={h} K={k} E={experts} '
              f'capacity={capacity} alignment={ALIGNMENT}; '
              f'(required, granted, dropped routes, kept routes)={summary}', flush=True)


def run_cuda_graph(args, buffer, mode):
    """Capture and replay ordinary and fused chains with changing device-side route counts."""
    rank, world = dist.get_rank(), dist.get_world_size()
    n, h, k, experts = args.num_tokens, args.hidden, args.num_topk, args.num_experts
    local_experts = experts // world
    worst = n * world
    source_rows = torch.arange(n, device='cuda') + rank * n

    def make_input(iteration):
        torch.manual_seed(7300 + iteration * world + rank)
        topk = torch.rand((n, experts), device='cuda').topk(k, dim=1).indices
        topk_weights = weights(source_rows + iteration, k)
        masked = (source_rows[:, None] + torch.arange(k, device='cuda') + iteration) % 7 == 0
        masked |= ((source_rows + iteration) % 31 == 0)[:, None]
        topk.masked_fill_(masked, -1)
        topk_weights.masked_fill_(masked, 0)
        x = payload(source_rows + iteration * world * n, h)
        nr, nrd, ne, token_mask, _ = buffer.get_dispatch_layout(topk, experts)
        return x, topk, topk_weights, nr, nrd, ne, token_mask

    initial = make_input(0)
    static = tuple(t.clone() for t in initial)
    static_x, static_topk, static_w, static_nr, static_nrd, static_ne, static_mask = static

    def load(spec):
        for dst, src in zip(static, spec):
            dst.copy_(src)

    dispatch_args = dict(
        x=static_x, num_tokens_per_rank=static_nr, num_tokens_per_rdma_rank=static_nrd,
        num_tokens_per_expert=static_ne, is_token_in_rank=static_mask,
        topk_idx=static_topk, topk_weights=static_w, expert_alignment=ALIGNMENT)

    def capture(step):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                step()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        dist.barrier(device_ids=[torch.cuda.current_device()])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = step()
        torch.cuda.synchronize()
        dist.barrier(device_ids=[torch.cuda.current_device()])
        return graph, result

    def normal_step():
        rx, ids, w, counts, handle, _ = buffer.dispatch(
            num_worst_tokens=worst, **dispatch_args)
        combined, combined_w, _ = buffer.combine(rx, handle, topk_weights=w)
        return rx, ids, w, counts, handle, combined, combined_w

    normal_graph, normal_result = capture(normal_step)
    normal_x, normal_ids, normal_w, normal_counts, _, normal_combined, normal_combined_w = normal_result
    assert normal_counts == []
    assert normal_x.size(0) == normal_ids.size(0) == normal_w.size(0) == worst

    # K routes per received token plus one partial alignment interval per local expert.
    scatter_capacity = worst * k + local_experts * (ALIGNMENT - 1)
    graph_sx = static_x.new_full((scatter_capacity, h), 13)
    graph_si = torch.full((worst, k), 17, dtype=torch.int32, device='cuda')
    graph_sm = torch.full((scatter_capacity,), 19, dtype=torch.int32, device='cuda')
    graph_sw = torch.full((scatter_capacity,), -5, dtype=torch.float32, device='cuda')
    graph_out = torch.full_like(static_x, 23)
    graph_out_grad = torch.full((n, k), -3, dtype=torch.float32, device='cuda')

    def fused_step():
        _, ids, w, counts, handle, _ = buffer.dispatch_scatter(
            scatter_x=graph_sx, scatter_output_index=graph_si,
            scatter_m_indices=graph_sm, scatter_topk_weights=graph_sw,
            num_worst_tokens=worst, **dispatch_args)
        # Expert-dependent, row-order-independent gradients allow an exact eager comparison
        # even though the two scatter calls use independent atomic placement orders.
        row_grad = graph_sm.float() + 1
        combined, grad, _ = buffer.combine_gather(
            graph_sx, handle, graph_si, ids, w, topk_weights=row_grad,
            out=graph_out, out_topk_weights=graph_out_grad)
        return ids, w, counts, handle, combined, grad

    fused_graph, fused_result = capture(fused_step)
    fused_ids, fused_w, fused_counts, _, fused_combined, fused_grad = fused_result
    assert fused_counts == []
    assert fused_combined.data_ptr() == graph_out.data_ptr()
    assert fused_grad.data_ptr() == graph_out_grad.data_ptr()

    # A single aligned block forces drops. Unlike the lossless graph above, overflowing ranks may
    # keep different routes on different calls, so validate the actual placement and derive the
    # combine reference from the indices produced by each replay rather than another dispatch.
    overflow_capacity = ALIGNMENT
    overflow_sx = static_x.new_full((overflow_capacity, h), 13)
    overflow_si = torch.full((worst, k), 17, dtype=torch.int32, device='cuda')
    overflow_sm = torch.full((overflow_capacity,), 19, dtype=torch.int32, device='cuda')
    overflow_sw = torch.full((overflow_capacity,), -5, dtype=torch.float32, device='cuda')
    overflow_stats = torch.full((4, local_experts), -7, dtype=torch.int32, device='cuda')
    overflow_out = torch.full_like(static_x, 23)
    overflow_out_grad = torch.full((n, k), -3, dtype=torch.float32, device='cuda')

    def overflow_step():
        _, ids, w, counts, handle, _ = buffer.dispatch_scatter(
            scatter_x=overflow_sx, scatter_output_index=overflow_si,
            scatter_m_indices=overflow_sm, scatter_topk_weights=overflow_sw,
            drop_on_overflow=True, scatter_stats=overflow_stats,
            num_worst_tokens=worst, **dispatch_args)
        row_grad = overflow_sm.float() + 1
        combined, grad, _ = buffer.combine_gather(
            overflow_sx, handle, overflow_si, ids, w, topk_weights=row_grad,
            out=overflow_out, out_topk_weights=overflow_out_grad)
        return ids, w, counts, handle, combined, grad

    overflow_graph, overflow_result = capture(overflow_step)
    overflow_ids, overflow_w, overflow_counts, overflow_handle, overflow_combined, overflow_grad = overflow_result
    assert overflow_counts == []
    assert overflow_combined.data_ptr() == overflow_out.data_ptr()
    assert overflow_grad.data_ptr() == overflow_out_grad.data_ptr()

    def check_overflow_replay():
        actual = overflow_handle[-4][-1].item()
        assert 0 <= actual <= worst
        assert overflow_ids.shape == overflow_w.shape == (worst, k)
        assert (overflow_si[actual:] == -1).all().item()

        valid = (overflow_ids >= 0) & (overflow_si >= 0)
        dropped = (overflow_ids >= 0) & (overflow_si < 0)
        assert (overflow_w[dropped] == 0).all().item()
        pos = overflow_si[valid].long()
        assert pos.unique().numel() == pos.numel()
        if pos.numel():
            assert int(pos.min()) >= 0 and int(pos.max()) < overflow_capacity

        expected_sm = torch.full_like(overflow_sm, -1)
        expected_sw = torch.zeros_like(overflow_sw)
        expected_sm[pos] = overflow_ids[valid].int()
        expected_sw[pos] = overflow_w[valid]
        torch.testing.assert_close(overflow_sm, expected_sm, rtol=0, atol=0)
        torch.testing.assert_close(overflow_sw, expected_sw, rtol=0, atol=0)

        raw = torch.bincount(overflow_ids[overflow_ids >= 0], minlength=local_experts)
        required = (raw + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
        starts, grants = [], []
        acc = 0
        for need in required.cpu().tolist():
            remaining = overflow_capacity - acc
            grant = need if acc + need <= overflow_capacity else max(0, remaining // ALIGNMENT * ALIGNMENT)
            starts.append(acc)
            grants.append(grant)
            acc += grant
        kept = torch.bincount(overflow_ids[valid], minlength=local_experts)
        expected_stats = torch.stack((
            torch.tensor(starts, dtype=torch.int32, device='cuda'), kept.int(),
            torch.tensor(grants, dtype=torch.int32, device='cuda'), required.int()))
        torch.testing.assert_close(overflow_stats, expected_stats, rtol=0, atol=0)
        drop_total = dropped.sum().to(torch.int64)
        dist.all_reduce(drop_total)
        assert int(drop_total) > 0, 'overflow graph replay did not drop any route'

        all_topk = torch.empty((world * n, k), dtype=torch.int64, device='cuda')
        dist.all_gather_into_tensor(all_topk, static_topk)
        all_indices = [torch.empty_like(overflow_si) for _ in range(world)]
        dist.all_gather(all_indices, overflow_si)
        source_global_rows = source_rows
        expected_scale = torch.zeros((n, k), dtype=torch.float32, device='cuda')
        expected_grad = torch.zeros_like(expected_scale)
        for dest in range(world):
            dest_local = all_topk - dest * local_experts
            dest_local.masked_fill_((dest_local < 0) | (dest_local >= local_experts), -1)
            dest_rows = (dest_local >= 0).any(dim=1).nonzero().flatten()
            pos_map = torch.full((world * n,), -1, dtype=torch.int64, device='cuda')
            pos_map[dest_rows] = torch.arange(dest_rows.numel(), device='cuda')
            recv_pos = pos_map[source_global_rows]
            dest_pos = all_indices[dest][recv_pos.clamp_min(0)]
            route_mask = ((static_topk >= 0) &
                          (static_topk.div(local_experts, rounding_mode='floor') == dest))
            keep = route_mask & (recv_pos[:, None] >= 0) & (dest_pos >= 0)
            expected_scale += torch.where(keep, static_w, 0)
            route_grad = static_topk.remainder(local_experts).float() + 1
            expected_grad += torch.where(keep, route_grad, 0)

        expected = static_x * expected_scale.sum(1, keepdim=True).bfloat16()
        torch.testing.assert_close(overflow_combined, expected, rtol=0, atol=0)
        torch.testing.assert_close(overflow_grad, expected_grad, rtol=0, atol=0)

    observed = []
    for iteration in (1, 2):
        load(make_input(iteration))
        rx, ids, w, counts, handle, _ = buffer.dispatch(**dispatch_args)
        actual = rx.size(0)
        assert 0 < actual < worst
        observed.append(actual)
        ref_combined, ref_combined_w, _ = buffer.combine(rx, handle, topk_weights=w)

        normal_graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(normal_x[:actual], rx, rtol=0, atol=0)
        torch.testing.assert_close(normal_ids[:actual], ids, rtol=0, atol=0)
        torch.testing.assert_close(normal_w[:actual], w, rtol=0, atol=0)
        assert (normal_ids[actual:] == -1).all().item()
        torch.testing.assert_close(normal_combined, ref_combined, rtol=0, atol=0)
        torch.testing.assert_close(normal_combined_w, ref_combined_w, rtol=0, atol=0)

        exact_sx = static_x.new_empty((0, h))
        exact_si = torch.empty((0, k), dtype=torch.int32, device='cuda')
        exact_sm = torch.empty(0, dtype=torch.int32, device='cuda')
        exact_sw = torch.empty(0, dtype=torch.float32, device='cuda')
        _, exact_ids, exact_w, exact_counts, exact_handle, _ = buffer.dispatch_scatter(
            scatter_x=exact_sx, scatter_output_index=exact_si,
            scatter_m_indices=exact_sm, scatter_topk_weights=exact_sw, **dispatch_args)
        assert exact_counts == counts and exact_ids.size(0) == actual
        exact_row_grad = exact_sm.float() + 1
        exact_combined, exact_grad, _ = buffer.combine_gather(
            exact_sx, exact_handle, exact_si, exact_ids, exact_w,
            topk_weights=exact_row_grad)

        fused_graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(fused_ids[:actual], exact_ids, rtol=0, atol=0)
        torch.testing.assert_close(fused_w[:actual], exact_w, rtol=0, atol=0)
        assert (fused_ids[actual:] == -1).all().item()
        assert (graph_si[actual:] == -1).all().item()
        valid = (exact_ids >= 0) & (graph_si[:actual] >= 0)
        pos = graph_si[:actual][valid].long()
        src = valid.nonzero()[:, 0]
        assert pos.unique().numel() == pos.numel()
        torch.testing.assert_close(graph_sx[pos], rx[src], rtol=0, atol=0)
        torch.testing.assert_close(graph_sm[pos], exact_ids[valid].int(), rtol=0, atol=0)
        torch.testing.assert_close(graph_sw[pos], exact_w[valid], rtol=0, atol=0)
        torch.testing.assert_close(fused_combined, exact_combined, rtol=0, atol=0)
        torch.testing.assert_close(fused_grad, exact_grad, rtol=0, atol=0)

        overflow_graph.replay()
        torch.cuda.synchronize()
        check_overflow_replay()

    if rank == 0:
        print(f'[{mode} CUDA GRAPH] PASS EP={world} N={n} H={h} K={k} E={experts} '
              f'worst={worst} scatter_capacity={scatter_capacity} '
              f'overflow_capacity={overflow_capacity} actual={observed}; '
              'ordinary, fused and worst-case overflow replay=2', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-tokens', type=int, default=4096)
    parser.add_argument('--hidden', type=int, default=7168)
    parser.add_argument('--num-topk', type=int, default=8)
    parser.add_argument('--num-experts', type=int, default=256)
    parser.add_argument('--iters', type=int, default=50)
    parser.add_argument('--intranode-smoke', action='store_true')
    parser.add_argument('--mask-routes', action='store_true',
                        help='mask some routes with -1, including tokens with no valid route')
    parser.add_argument('--overflow', action='store_true',
                        help='test fixed-capacity dispatch_scatter, cached replay and combine_gather')
    parser.add_argument('--cuda-graph', action='store_true',
                        help='capture/replay ordinary, fused and overflowing internode chains with num_worst_tokens')
    parser.add_argument('--skip-benchmark', action='store_true',
                        help='run correctness checks only')
    args = parser.parse_args()
    world = int(os.environ.get('WORLD_SIZE', 1))
    local = int(os.environ.get('LOCAL_WORLD_SIZE', 1))
    if args.intranode_smoke:
        if world != local or world not in (2, 4, 8):
            parser.error('--intranode-smoke requires one node with 2, 4 or 8 ranks')
        mode = 'INTRANODE SMOKE ONLY'
    else:
        if local != 8 or world <= 8 or world % local:
            parser.error('RDMA baseline requires multiple nodes with 8 ranks each')
        if (os.getenv('DEEP_EP_NORMAL_MNVL', '0').lower() in ('1', 'true', 'yes', 'on')
                or os.getenv('ROCSHMEM_IPC_MNVL') == '1' or os.getenv('ROCSHMEM_BACKEND') == 'ipc'):
            parser.error('disable MNVL and IPC-only mode for the RDMA baseline')
        mode = 'INTERNODE RDMA'
    assert args.num_experts % world == 0 and 1 <= args.num_topk <= min(8, args.num_experts)
    assert args.num_tokens > 0 and args.hidden > 0 and args.hidden % 1024 == 0 and args.iters > 0
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl')
    deep_ep.Buffer.set_num_sms(60)
    configs = [deep_ep.Buffer.get_dispatch_config(world), deep_ep.Buffer.get_combine_config(world)]
    nvl = max(c.get_nvl_buffer_size_hint(args.hidden * 2, world) for c in configs)
    rdma = max(c.get_rdma_buffer_size_hint(args.hidden * 2, world) for c in configs)
    buf = deep_ep.Buffer(dist.group.WORLD, nvl, rdma, num_qps_per_rank=60, explicitly_destroy=True)
    try:
        if buf.runtime.get_num_rdma_ranks() != world // local:
            raise RuntimeError('DeepEP RDMA group size does not match the torchrun node count')
        if args.cuda_graph:
            run_cuda_graph(args, buf, mode)
        elif args.overflow:
            run_overflow(args, buf, mode)
        else:
            run(args, buf, mode)
    finally:
        buf.destroy()
        dist.destroy_process_group()
