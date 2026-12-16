# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""NORMAL MNVL fused-scatter transport regression (no model weights).

Run with torchrun on an MNVL-capable group, with one process per GPU:
    DEEP_EP_NORMAL_MNVL=1 torchrun <distributed options> tests/test_mnvl_dispatch_scatter.py

Checks register/copy fallback widths, scales, exact and bounded capacities,
empty receives, independently sized payload/index buffers, grow/shrink reuse,
and both stream-allocation modes. The delayed compute stream exposes resize_'s
preserving-copy race after previous_event.
"""

import argparse
import datetime
import json
import os

import torch
import torch.distributed as dist

import deep_ep


def payload(rows, hidden, scales, topk, local_experts, rank, world, step, hot_owner):
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    r = torch.arange(rows, device=device)
    c = torch.arange(hidden, device=device)
    dtype = torch.float8_e4m3fn if scales else torch.bfloat16
    x = ((r[:, None] + c[None, :] + rank + step) % 15 - 7).to(dtype)
    x[:, 0] = rank + 1
    x[:, 1] = r % 16
    x[:, 2] = (r // 16) % 16
    x[:, 3] = step + 1
    scale = None
    if scales:
        scale = torch.pow(2., ((r[:, None] + torch.arange(scales, device=device)[None, :] + rank) % 4 - 2).float()).contiguous()
    k = torch.arange(topk, device=device)[None, :]
    if hot_owner is None:
        ids = ((r[:, None] * 3 + rank * local_experts + k * 17) % (local_experts * world)).long().contiguous()
    else:
        ids = (k + hot_owner * local_experts).expand(rows, -1).long().contiguous()
    weights = torch.full((rows, topk), 1. / topk, device=device)
    return x, scale, ids, weights


def check_case(buffer, config, buffers, inputs, experts, allocate, asynchronous, bounded, delay_cycles,
               skewed_indices=None, single_rank=False):
    x, scale, ids, weights = inputs
    sx, ss, index, expert_ids = buffers
    nr, nrd, ne, which, _ = buffer.get_dispatch_layout(ids, experts, async_finish=False)
    common = dict(num_tokens_per_rank=nr, num_tokens_per_rdma_rank=nrd,
                  num_tokens_per_expert=ne, is_token_in_rank=which,
                  topk_idx=ids, topk_weights=weights, expert_alignment=256,
                  config=config, allocate_on_comm_stream=allocate)
    data = (x, scale) if scale is not None else x
    # The reference run only produces the baseline layout: it needs neither async completion nor
    # comm-stream allocation, and asking for the latter without the former is rejected.
    reference, reference_ids, reference_weights, counts, _, _ = buffer.dispatch(
        data, async_finish=False, **dict(common, allocate_on_comm_stream=False))
    torch.cuda.synchronize()
    rx, rs = reference if scale is not None else (reference, None)

    if skewed_indices is not None:
        assert not bounded
        required_rows = sum(counts)
        retained_rows = max(sx.size(0), required_rows + 256)
        sx.resize_((retained_rows, x.size(1)))
        if ss is not None:
            ss.resize_((retained_rows, scale.size(1)))
        index_capacity = {'empty': 0, 'short': max(0, required_rows - 1),
                          'exact': required_rows}[skewed_indices]
        # Reuse the oversized payload with an independently allocated index table.
        # Empty/short tables must grow even if payload storage does not change;
        # exact tables must be accepted despite being smaller than retained_rows.
        expert_ids = torch.empty((index_capacity,), device=x.device, dtype=torch.int32)
        assert expert_ids.numel() < sx.size(0)

    if bounded:
        worst = max(1, x.size(0) * dist.get_world_size())
        rows = worst * ids.size(1) + (experts // dist.get_world_size()) * 255
        sx.resize_((rows, x.size(1)))
        index.resize_((worst, ids.size(1)))
        expert_ids.resize_((rows,))
        if ss is not None:
            ss.resize_((rows, scale.size(1)))
        common['num_worst_tokens'] = worst

    # Poison old storage before capturing the input dependency. Any later
    # preserving copy must finish before receive scatter writes the new storage.
    sx.fill_(0)
    index.fill_(-99)
    expert_ids.fill_(123)
    if ss is not None:
        ss.fill_(-31)
    torch.cuda.synchronize()
    previous = buffer.capture()
    if delay_cycles and not bounded:
        torch.cuda._sleep(delay_cycles)
    _, got_ids, got_weights, got_counts, handle, event = buffer.dispatch_scatter(
        data, sx, index, scatter_x_scales=ss, scatter_m_indices=expert_ids,
        previous_event=previous, async_finish=asynchronous, **common)
    if asynchronous:
        event.current_stream_wait()
    torch.cuda.synchronize()

    if not bounded:
        assert got_counts == counts
    if skewed_indices is not None:
        assert sx.size(0) == retained_rows
        assert expert_ids.numel() == required_rows
        assert expert_ids.numel() < sx.size(0)
    assert torch.equal(got_ids[:rx.size(0)], reference_ids)
    assert torch.equal(got_weights[:rx.size(0)], reference_weights)
    if bounded:
        assert (got_ids[rx.size(0):] == -1).all().item()
    valid = got_ids >= 0
    positions = index[valid].long()
    assert index.shape == got_ids.shape
    assert positions.unique().numel() == positions.numel()
    if positions.numel():
        assert positions.min().item() >= 0 and positions.max().item() < sum(counts)
        assert torch.equal(expert_ids[positions].long(), got_ids[valid].long())
        source_rows = torch.arange(got_ids.size(0), device=x.device)[:, None].expand_as(got_ids)[valid]
        # Byte comparison covers every element, including wide-row copy fallback.
        assert torch.equal(sx.view(torch.uint8)[positions], rx.view(torch.uint8)[source_rows])
        if scale is not None:
            assert torch.equal(ss[positions], rs[source_rows])
    padding = torch.ones(expert_ids.numel(), device=x.device, dtype=torch.bool)
    padding[positions] = False
    assert (expert_ids[padding] == -1).all().item()

    # Roundtrip the original received rows without introducing GEMM precision.
    # `dispatch_scatter` writes only the expert-major `scatter_x`: the token-ordered `recv_x` is
    # left untouched by design, so rebuilding it from the index is the only valid source of the
    # received payload. The sender masks routes that are not local to the destination as -1, so
    # the row has to be located through the first *valid* route, not through k=0.
    num_recv_rows = got_ids.size(0)
    src_row = torch.full((num_recv_rows,), -1, dtype=torch.long, device=x.device)
    first_valid = valid.float().argmax(dim=1)
    has_route = valid.any(dim=1)
    if index.size(0) >= num_recv_rows:
        src_row[has_route] = index[torch.arange(num_recv_rows, device=x.device)[has_route],
                                   first_valid[has_route]].long()
    recv_x = torch.zeros((num_recv_rows, sx.size(1)), device=sx.device, dtype=sx.dtype)
    recv_x[has_route] = sx[src_row[has_route]]
    factor = torch.where(valid, got_weights, 0).sum(1)
    routed = (recv_x.float() * factor[:, None]).to(torch.bfloat16)
    if bounded:
        routed[~valid.any(1)] = 0
    previous = buffer.capture()
    combined, _, event = buffer.combine(routed, handle, config=config, previous_event=previous,
                                        async_finish=asynchronous,
                                        allocate_on_comm_stream=allocate)
    if asynchronous:
        event.current_stream_wait()
    torch.cuda.synchronize()
    # The sender masks a route whose expert is not local to the destination (index -1, weight 0),
    # so each destination rank contributes `x * (local routes / top-k)` and the sum over the
    # ranks that received the token restores `x` exactly.
    torch.testing.assert_close(combined, x.to(torch.bfloat16), rtol=0, atol=0)

    # Fused roundtrip: the scatter layout feeds the gather that reduces the same slots back, so
    # `scatter_output_index`/`scatter_x` are the gather's index/payload with nothing in between.
    # Bounded and skewed cases carry an oversized index table, which the gather reads as the
    # token count; only the exact-size forward layout is a legal gather input.
    if scale is None and not bounded and skewed_indices is None:
        previous = buffer.capture()
        gathered, _, _ = buffer.combine_gather(
            sx, handle, gather_index=index, gather_topk_ids=got_ids, gather_weights=got_weights,
            config=config, previous_event=previous, async_finish=asynchronous,
            allocate_on_comm_stream=allocate)
        torch.cuda.synchronize()
        # Every contributing rank's partial sum takes one extra bf16 round-trip through its slot.
        # With all of a token's routes on one rank there is a single partial, so the round-trip is
        # exact; a token split across ranks rounds once per rank, which is a few bf16 ulps of the
        # payload magnitude (integers up to `world + 1`), not a row-mapping error.
        if single_rank:
            torch.testing.assert_close(gathered, x.to(torch.bfloat16), rtol=0, atol=0)
        else:
            torch.testing.assert_close(gathered, x.to(torch.bfloat16), rtol=0,
                                       atol=1e-2 * (dist.get_world_size() + 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-experts', type=int, default=23, choices=[22, 23])
    parser.add_argument('--delay-cycles', type=int, default=20_000_000)
    args = parser.parse_args()
    if args.delay_cycles < 0:
        parser.error('--delay-cycles must be nonnegative')
    if os.environ.get('DEEP_EP_NORMAL_MNVL') != '1':
        parser.error('Set DEEP_EP_NORMAL_MNVL=1 on every node')
    torch.set_num_threads(1)
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('gloo', timeout=datetime.timedelta(seconds=180))
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world in (2, 4, 8, 16, 32, 40)
    config = deep_ep.Config(8, 4, 128)
    buffer = deep_ep.Buffer(dist.group.WORLD, 512 * 1024 * 1024, 0,
                            low_latency_mode=False, explicitly_destroy=True)
    assert buffer.runtime.get_num_rdma_ranks() == 1
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    cases = 0
    families = [(4096, 1), (8192, 32), (4096, 257), (512, 0)]
    for hidden, scales in families:
        dtype = torch.float8_e4m3fn if scales else torch.bfloat16
        # `allocate_on_comm_stream` is only legal together with async completion, so the matrix
        # covers the three valid combinations instead of the four fields.
        for allocate, asynchronous in ((False, False), (False, True), (True, True)):
            sx = torch.empty((0, hidden), device=device, dtype=dtype)
            ss = torch.empty((0, scales), device=device) if scales else None
            index = torch.empty((0, 8), device=device, dtype=torch.int32)
            expert_ids = torch.empty((0,), device=device, dtype=torch.int32)
            buffers = sx, ss, index, expert_ids
            for step, (rows, owner) in enumerate([(32, 0), (512, 0), (96, 1), (0, 0), (257, None)]):
                inputs = payload(rows, hidden, scales, 8, args.local_experts, rank, world, step, owner)
                check_case(buffer, config, buffers, inputs, args.local_experts * world,
                           allocate, asynchronous, False, args.delay_cycles,
                           single_rank=owner is not None)
                cases += 1
            for step, (rows, skew) in enumerate(
                    [(32, 'empty'), (32, 'short'), (32, 'exact'), (0, 'empty')], start=5):
                inputs = payload(rows, hidden, scales, 8, args.local_experts, rank, world, step, 0)
                check_case(buffer, config, buffers, inputs, args.local_experts * world,
                           allocate, asynchronous, False, args.delay_cycles,
                           skewed_indices=skew)
                cases += 1
            inputs = payload(32, hidden, scales, 8, args.local_experts, rank, world, 9, None)
            check_case(buffer, config, buffers, inputs, args.local_experts * world,
                       allocate, asynchronous, True, 0)
            cases += 1
    # The fused scatter resolves one route per lane of its subgroup: full warps up to EP16,
    # 32 lanes at EP32 and 16 at EP40, so the widest legal top-k follows the group width.
    topk = 64 if world <= 16 else (16 if world == 40 else 32)
    wide_local_experts = max(args.local_experts, (topk + world - 1) // world)
    inputs = payload(4, 512, 1, topk, wide_local_experts, rank, world, 0, None)
    buffers = (torch.empty((0, 512), device=device, dtype=torch.float8_e4m3fn),
               torch.empty((0, 1), device=device),
               torch.empty((0, topk), device=device, dtype=torch.int32),
               torch.empty((0,), device=device, dtype=torch.int32))
    check_case(buffer, config, buffers, inputs, wide_local_experts * world, False, True, False, args.delay_cycles)
    cases += 1
    dist.barrier()
    buffer.destroy()
    dist.barrier()
    if rank == 0:
        print(json.dumps(dict(passed=True, ranks=world, cases_per_rank=cases,
                              local_experts=args.local_experts, tested_topk_limit=topk)), flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
