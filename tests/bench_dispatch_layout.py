# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""EP2 A/B benchmark, run separately on the baseline and integrated builds.

HIP_VISIBLE_DEVICES=4,5 torchrun --standalone --nproc-per-node=2 \
  tests/bench_dispatch_layout.py --standalone-lib /path/to/libdpep_opt.so --profile
Omit --standalone-lib to measure just the installed DeepEP build.
"""
import argparse
import ctypes
import json
import os
import statistics
import time

import torch
import torch.distributed as dist

import deep_ep
from test_dispatch_layout import check, reference


def load_standalone(path):
    fn = ctypes.CDLL(os.path.expanduser(path)).dpep_layout_v1
    fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def measure(fn, iters):
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    begin = time.perf_counter_ns()
    for _ in range(iters):
        fn()
    cpu_us = (time.perf_counter_ns() - begin) / (1000 * iters)
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) * 1000 / iters, cpu_us


def profile_kernels(methods):
    from torch.profiler import profile, ProfilerActivity
    # A new profiler session can perturb the first launches. Warm up inside
    # that session and alternate AB / BA to avoid assigning startup and clock
    # transitions to only one implementation. Both paths use the same input.
    warmup, samples = 50, 200
    order = list(methods.values())
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(warmup + samples):
            for fn in order:
                fn()
            order.reverse()
        torch.cuda.synchronize()
    times = {name: [] for name in methods}
    native = 'out' if 'out' in methods else 'api'
    for event in prof.events():
        if event.device_type != torch.autograd.DeviceType.CUDA or 'layout' not in event.name:
            continue
        name = 'standalone_out' if 'layout_hist_kernel' in event.name else native
        times[name].append(event.self_device_time_total)
    for name, values in times.items():
        assert len(values) == warmup + samples, f'{name}: unexpected layout kernel count {len(values)}'
    return {name: statistics.median(values[warmup:]) for name, values in times.items()}


def run_case(buf, tokens, args, standalone):
    ranks, experts, k = dist.get_world_size(), args.experts, args.topk
    idx = torch.rand(tokens, experts, device='cuda').topk(k, dim=1, sorted=False).indices
    ref = reference(idx, ranks, experts, False)
    stream = torch.cuda.current_stream().cuda_stream

    def alloc():
        return (torch.empty(ranks, dtype=torch.int32, device='cuda'), None,
                torch.empty(experts, dtype=torch.int32, device='cuda'),
                torch.empty((tokens, ranks), dtype=torch.bool, device='cuda'))

    def api():
        return buf.get_dispatch_layout(idx, experts)

    def external(out):
        rc = standalone(idx.data_ptr(), out[0].data_ptr(), None, out[2].data_ptr(),
                        out[3].data_ptr(), tokens, k, ranks, experts, stream)
        if rc:
            raise RuntimeError(f'dpep_layout_v1 returned {rc}')
        return out

    def integrated():
        buf.get_dispatch_layout_out(idx, experts, *native_out)
        return native_out

    native_out, external_out = alloc(), alloc()
    methods = {'api': api}
    if hasattr(buf, 'get_dispatch_layout_out'):
        methods['out'] = integrated
    if standalone:
        methods['standalone_api'] = lambda: external(alloc())
        methods['standalone_out'] = lambda: external(external_out)
    for fn in methods.values():
        for _ in range(20):
            result = fn()
        check(result[:4], ref)

    data = {'rank': dist.get_rank(), 'tokens': tokens, 'experts': experts, 'topk': k}
    # Rotate order to avoid assigning all cold runs to the same implementation.
    samples = {name: [] for name in methods}
    order = list(methods)
    for _ in range(args.rounds):
        for name in order:
            samples[name].append(measure(methods[name], args.iters))
        order = order[1:] + order[:1]
    for name, values in samples.items():
        data[name] = dict(zip(('event_us', 'cpu_us'), map(statistics.median, zip(*values))))

    # Unroll the graph to amortize the CPU cost of replay. Capture and replay
    # on the same side stream; the external C ABI takes an explicit stream.
    kernel_methods = {name: methods[name] for name in ('out' if 'out' in methods else 'api',
                                                       'standalone_out') if name in methods}
    for name, fn in kernel_methods.items():
        graph = torch.cuda.CUDAGraph()
        side = torch.cuda.Stream()
        torch.cuda.synchronize()
        with torch.cuda.stream(side):
            stream = side.cuda_stream
            fn()
            with torch.cuda.graph(graph, stream=side):
                for _ in range(32):
                    outputs = fn()
            graph.replay()
            graph_us = [measure(graph.replay, 20)[0] / 32 for _ in range(args.rounds)]
            data[name]['graph_us'] = statistics.median(graph_us)
            check(outputs[:4], ref)
        stream = torch.cuda.current_stream().cuda_stream
    if args.profile:
        for name, duration in profile_kernels(kernel_methods).items():
            data[name]['kernel_us'] = duration
    print(json.dumps(data), flush=True)
    if args.require_no_regression:
        for name in ('api', 'out'):
            for metric in ('event_us', 'graph_us', 'kernel_us'):
                if metric in data[name]:
                    actual = data[name][metric]
                    target = data['standalone_' + name][metric]
                    assert actual <= target, f'{tokens=} {name} {metric}: {actual:.3f} > {target:.3f}'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--standalone-lib')
    p.add_argument('--tokens', type=int, nargs='+', default=[40, 128, 320, 800, 1600, 3200])
    p.add_argument('--experts', type=int, default=256)
    p.add_argument('--topk', type=int, default=8)
    p.add_argument('--iters', type=int, default=200)
    p.add_argument('--rounds', type=int, default=5)
    p.add_argument('--profile', action='store_true')
    p.add_argument('--require-no-regression', action='store_true',
                   help='fail if API, preallocated, graph or profiled kernel time exceeds standalone')
    args = p.parse_args()
    if args.require_no_regression and not (args.standalone_lib and hasattr(deep_ep.Buffer, 'get_dispatch_layout_out')):
        p.error('--require-no-regression requires --standalone-lib and a build supporting the out API')
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl')
    assert dist.get_world_size() <= 8
    torch.manual_seed(100 + dist.get_rank())
    standalone = load_standalone(args.standalone_lib) if args.standalone_lib else None
    buf = deep_ep.Buffer(dist.group.WORLD, 0, 0, explicitly_destroy=True)
    try:
        print(f'benchmarking {deep_ep.__file__} rank={dist.get_rank()}', flush=True)
        for tokens in args.tokens:
            run_case(buf, tokens, args, standalone)
    finally:
        buf.destroy()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
