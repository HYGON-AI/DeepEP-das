# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Single-device layout regression. No transport, process group or model required.

Run with the built DeepEP package on PYTHONPATH: python tests/test_dispatch_layout.py
"""
import os
from unittest import TestCase
from unittest.mock import patch

import torch

import deep_ep
from deep_ep import deep_ep_cpp
from deep_ep.utils import _get_env_bool


def reference(idx, ranks, experts, rdma):
    # Use a CPU oracle independent of the HIP bit mask and histogram.
    idx = idx.cpu()
    valid = (idx >= 0) & (idx < experts)
    selected = idx[valid]
    counts = torch.bincount(selected, minlength=experts).int()
    mask = torch.zeros((len(idx), ranks), dtype=torch.bool, device='cpu')
    mask[valid.nonzero()[:, 0], selected // (experts // ranks)] = True
    nodes = mask.view(len(idx), ranks // 8, 8).any(2).sum(0).int() if rdma else None
    return mask.sum(0).int(), nodes, counts, mask


def check(actual, expected):
    for name, value, ref in zip(('rank', 'rdma', 'expert', 'mask'), actual, expected, strict=True):
        if ref is None:
            assert value is None, name
        else:
            assert value.dtype == ref.dtype and torch.equal(value.cpu(), ref), name


def make_buffer(ranks, mnvl=False, low_latency=False):
    # Layout is local. Zero communication bytes let us test logical EP sizes
    # (including the RDMA and EP40 fallback paths) without fabric/IPC setup.
    buf = deep_ep.Buffer.__new__(deep_ep.Buffer)
    buf.use_layout_opt = not _get_env_bool("DEEP_EP_DISABLE_LAYOUT_OPT", False)
    buf.runtime = deep_ep_cpp.Buffer(0, ranks, 0, 0, low_latency, True, False, False, False, False, 32, mnvl)
    buf.runtime.sync([], [], None)
    return buf


def check_shapes(buf, ranks, mnvl):
    experts = 256 if ranks == 2 else ranks * 8
    cases = [(0, 8), (1, 1), (40, 8), (128, 8), (129, 8), (257, 3), (3200, 8),
             (10241, 8), (16384, 16), (100, 0), (20481, 8)]
    for tokens, k in cases:
        idx = torch.randint(-1, experts, (tokens, k), device='cuda')
        if k > 1:
            idx[::3, 0] = -1
            idx[::3, 1] = experts - 1
        for mode in ('random', 'skewed', 'empty'):
            if mode != 'random':
                idx.fill_(0 if mode == 'skewed' else -1)
            expected = reference(idx, ranks, experts, ranks > 8 and not mnvl)
            actual = buf.get_dispatch_layout(idx, experts)
            assert actual[4].event is None
            check(actual[:4], expected)
            if ranks > 8 or mnvl:
                with TestCase().assertRaisesRegex(RuntimeError, 'intranode'):
                    buf.get_dispatch_layout_out(idx, experts, *actual[:4])
                continue
            for out in actual[:4]:
                if out is not None:
                    out.fill_(1)
            buf.get_dispatch_layout_out(idx, experts, *actual[:4])
            check(actual[:4], expected)


def check_topology_guards():
    for ranks, width in [(8, 4), (16, 4), (16, 16), (32, 16), (32, 32), (40, 40)]:
        with patch.dict(os.environ, ROCSHMEM_IPC_MNVL='1', ROCSHMEM_IPC_MNVL_NPES=str(width)):
            buf = make_buffer(ranks, low_latency=True)
        try:
            experts = ranks * 8
            idx = torch.tensor([[0, experts - 1]], device='cuda')
            n = buf.runtime.get_num_rdma_ranks()
            # Keep even a regressed fixed-width write inside the backing allocation.
            rdma = torch.full((max(n, ranks // 8) + 1,), -9876, dtype=torch.int32, device='cuda')
            rank = torch.empty(ranks, dtype=torch.int32, device='cuda')
            expert = torch.empty(experts, dtype=torch.int32, device='cuda')
            for tokens in (1, 3200):
                ids = idx.expand(tokens, -1).contiguous()
                mask = torch.empty((tokens, ranks), dtype=torch.bool, device='cuda')
                with TestCase().assertRaisesRegex(RuntimeError, 'intranode'):
                    buf.get_dispatch_layout_out(ids, experts, rank, rdma[:n] if ranks > 8 else None, expert, mask)
                assert rdma.tolist() == [-9876] * rdma.numel()
                stream = torch.cuda.current_stream()
                with TestCase().assertRaisesRegex(RuntimeError, 'variable IPC'):
                    buf.get_dispatch_layout(ids, experts)
                with TestCase().assertRaisesRegex(RuntimeError, 'variable IPC'):
                    buf.get_dispatch_layout(ids, experts, buf.capture(), True, True)
                assert torch.cuda.current_stream() == stream
        finally:
            buf.runtime.destroy()

    # Normal MNVL always has num_rdma_ranks == 1 and emits no RDMA counts, so
    # combining it with low_latency_mode must not be rejected when layered_nvl_peers != num_ranks.
    hybrid_cases = [
        (8, {'ROCSHMEM_IPC_MNVL': '1', 'ROCSHMEM_IPC_MNVL_NPES': '4'}),
        (16, {'ROCSHMEM_IPC_MNVL': '1', 'ROCSHMEM_IPC_MNVL_NPES': '4'}),
        (32, {'ROCSHMEM_IPC_MNVL': '1', 'ROCSHMEM_IPC_MNVL_NPES': '16'}),
        (40, {'ROCSHMEM_IPC_MNVL': '1', 'ROCSHMEM_IPC_MNVL_NPES': '4'}),
        # Runtime only: Buffer.__init__ rejects EP40 because 40 is not divisible by 32.
        (40, {'ROCSHMEM_IPC_MNVL': '1', 'ROCSHMEM_IPC_MNVL_NPES': '32'}),
        (16, {'ROCSHMEM_IPC_MNVL': '0'}),
        (32, {'ROCSHMEM_IPC_MNVL': '0'}),
        (40, {'ROCSHMEM_IPC_MNVL': '0'}),
    ]
    for ranks, env in hybrid_cases:
        with patch.dict(os.environ, env):
            buf = make_buffer(ranks, mnvl=True, low_latency=True)
        try:
            experts = ranks * 8
            idx = torch.randint(-1, experts, (64, 8), device='cuda')
            expected = reference(idx, ranks, experts, False)
            actual = buf.get_dispatch_layout(idx, experts)
            check(actual[:4], expected)
            async_res = buf.get_dispatch_layout(idx, experts, async_finish=True)
            async_res[-1].current_stream_wait()
            check(async_res[:4], expected)
            with TestCase().assertRaisesRegex(RuntimeError, 'intranode'):
                buf.get_dispatch_layout_out(idx, experts, *actual[:4])
        finally:
            buf.runtime.destroy()
    print('PASS: variable IPC guards', flush=True)


def check_disable_opt():
    with patch.dict(os.environ, DEEP_EP_DISABLE_LAYOUT_OPT='1'):
        buf = make_buffer(2)
        assert buf.use_layout_opt is False
        try:
            for tokens in (0, 128, 3200):
                ids = torch.randint(-1, 256, (tokens, 8), device='cuda')
                expected = reference(ids, 2, 256, False)
                actual = buf.get_dispatch_layout(ids, 256)
                check(actual[:4], expected)
                async_res = buf.get_dispatch_layout(ids, 256, async_finish=True)
                async_res[-1].current_stream_wait()
                check(async_res[:4], expected)
                for out in actual[:4]:
                    if out is not None:
                        out.fill_(1)
                buf.get_dispatch_layout_out(ids, 256, *actual[:4])
                check(actual[:4], expected)
            with TestCase().assertRaisesRegex(RuntimeError, 'divisible'):
                buf.get_dispatch_layout(ids, 255)
            # Runtime toggling on an existing Buffer.
            for enabled in (True, False):
                buf.use_layout_opt = enabled
                ids = torch.randint(-1, 256, (512, 8), device='cuda')
                expected = reference(ids, 2, 256, False)
                actual = buf.get_dispatch_layout(ids, 256)
                check(actual[:4], expected)
                for out in actual[:4]:
                    if out is not None:
                        out.fill_(1)
                buf.get_dispatch_layout_out(ids, 256, *actual[:4])
                check(actual[:4], expected)
        finally:
            buf.runtime.destroy()

        # Topology checks must still apply when layout optimization is disabled.
        internode_buf = make_buffer(16)
        try:
            ids = torch.randint(128, (32, 8), device='cuda')
            actual = internode_buf.get_dispatch_layout(ids, 128)
            with TestCase().assertRaisesRegex(RuntimeError, 'intranode'):
                internode_buf.get_dispatch_layout_out(ids, 128, *actual[:4])
        finally:
            internode_buf.runtime.destroy()

        with patch.dict(os.environ, ROCSHMEM_IPC_MNVL='1', ROCSHMEM_IPC_MNVL_NPES='4'):
            var_buf = make_buffer(8, low_latency=True)
        try:
            ids = torch.randint(64, (32, 8), device='cuda')
            with TestCase().assertRaisesRegex(RuntimeError, 'variable IPC'):
                var_buf.get_dispatch_layout(ids, 64)
        finally:
            var_buf.runtime.destroy()
    print('PASS: DEEP_EP_DISABLE_LAYOUT_OPT', flush=True)


def check_streams(buf):
    idx = torch.randint(256, (3200, 8), device='cuda')
    expected = reference(idx, 2, 256, False)
    outputs = buf.get_dispatch_layout(idx, 256)[:4]
    with TestCase().assertRaisesRegex(RuntimeError, 'divisible'):
        buf.get_dispatch_layout(idx, 255)
    with TestCase().assertRaisesRegex(RuntimeError, 'divisible'):
        buf.get_dispatch_layout(idx, 255, buf.capture(), True, True)
    with TestCase().assertRaisesRegex(RuntimeError, 'divisible'):
        buf.get_dispatch_layout_out(idx, 255, outputs[0], None, outputs[2][:255], outputs[3])

    # Cover both comm_stream histogram (<= 256 tokens) and legacy fallback (> 256 tokens).
    for sample in (idx[:128], idx[:256], idx[:257], idx):
        sample_ref = reference(sample, 2, 256, False)
        for async_finish, previous, allocate in [(True, False, False), (True, True, True), (False, True, False)]:
            result = buf.get_dispatch_layout(sample, 256, buf.capture() if previous else None, async_finish, allocate)
            if async_finish:
                result[-1].current_stream_wait()
            check(result[:4], sample_ref)

    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    pending = []
    for step in range(64):
        with torch.cuda.stream(streams[step % 2]):
            experts = [256, 512, 1024, 16][step % 4]
            ids = torch.randint(-1, experts, (129 + step * 31, 8), device='cuda')
            pending.append((ids, experts, buf.get_dispatch_layout(ids, experts)[:4]))
    torch.cuda.synchronize()
    for ids, experts, result in pending:
        check(result, reference(ids, 2, experts, False))
    check(outputs, expected)  # later calls must not invalidate earlier results

    # Replay two different graphs after their cached workspace has been
    # replaced. Every captured output must survive subsequent layout calls.
    graphs = []
    for stream in streams:
        graph = torch.cuda.CUDAGraph()
        ids = idx.clone()
        with torch.cuda.graph(graph, stream=stream):
            first = buf.get_dispatch_layout(ids, 256)[:4]
            second = buf.get_dispatch_layout(ids, 256)[:4]
            buf.get_dispatch_layout_out(ids, 256, *second)
        graphs.append((graph, ids, first, second))
    for step in range(12):
        for stream, (graph, ids, _, _) in zip(streams, graphs):
            with torch.cuda.stream(stream):
                if step % 2:
                    ids.random_(-1, 256)
                else:
                    ids.fill_(-1)
                graph.replay()
        eager = buf.get_dispatch_layout(idx, 256)
        torch.cuda.synchronize()
        check(eager[:4], expected)
        for _, ids, first, second in graphs:
            ref = reference(ids, 2, 256, False)
            check(first, ref)
            check(second, ref)

    for experts in (4096, 4098, 256):
        ids = torch.randint(experts, (321, 8), device='cuda')
        check(buf.get_dispatch_layout(ids, experts)[:4], reference(ids, 2, experts, False))

    with TestCase().assertRaisesRegex(RuntimeError, 'per_rdma'):
        buf.get_dispatch_layout_out(idx, 256, outputs[0], outputs[0][:1], *outputs[2:])

    for bad in (outputs[0].long(), outputs[0][:1], outputs[2][:2]):
        try:
            buf.get_dispatch_layout_out(idx, 256, bad, *outputs[1:])
        except RuntimeError:
            continue
        raise AssertionError('invalid or aliased output accepted')


def test_dispatch_layout():
    torch.manual_seed(73)
    torch.set_num_threads(1)
    for ranks, mnvl in [(2, False), (4, False), (8, False), (16, False), (32, False),
                        (8, True), (16, True), (32, True), (40, True)]:
        buf = make_buffer(ranks, mnvl)
        try:
            check_shapes(buf, ranks, mnvl)
            if ranks == 2:
                check_streams(buf)
            if ranks > 8 or mnvl:
                for tokens in (1, 3200):
                    idx = torch.randint(ranks * 8, (tokens, 8), device='cuda')
                    result = buf.get_dispatch_layout(idx, ranks * 8, async_finish=True)
                    result[-1].current_stream_wait()
                    check(result[:4], reference(idx, ranks, ranks * 8, ranks > 8 and not mnvl))
            print(f'PASS: logical EP{ranks}, mnvl={mnvl}', flush=True)
        finally:
            buf.runtime.destroy()
    check_topology_guards()
    check_disable_opt()


if __name__ == '__main__':
    test_dispatch_layout()
