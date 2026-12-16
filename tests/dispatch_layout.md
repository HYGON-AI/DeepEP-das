# Dispatch layout: single-pass HIP path

`Buffer.get_dispatch_layout(idx, experts)` still returns independent tensors and
an `EventOverlap`. No external library or Python patch is needed. For repeated
intranode calls with a fixed shape, reuse **caller-owned** outputs on the current stream:

```python
nr, nrdma, ne, mask, _ = buffer.get_dispatch_layout(topk_idx, num_experts)
# Consume the first result before overwriting it. next_idx has the same shape.
buffer.get_dispatch_layout_out(next_idx, num_experts, nr, nrdma, ne, mask)
```

The out API writes in place, returns `None`, and never waits for consumers on
other streams. Pass contiguous, non-overlapping tensors. Use the original API
with `previous_event` or `async_finish` for communication-stream handoffs.

The out API requires one ordinary IPC group (at most eight ranks, normal MNVL
off) and `nrdma=None`. The allocating API keeps the legacy kernel for standard
internode and normal MNVL layouts, including small asynchronous calls. Normal
MNVL produces no RDMA counts, so its layout does not require the low-latency
IPC group to span all ranks. Outside normal MNVL, incompatible low-latency IPC
widths are rejected because the legacy RDMA kernel counts groups of eight.
This does not change the low-latency dispatch/combine APIs.

Both APIs require `num_experts` to be divisible by the group size. Eligible
intranode calls use the histogram by default. Set `DEEP_EP_DISABLE_LAYOUT_OPT=1`
before creating the Python `Buffer` to force the original communication-stream
path for `get_dispatch_layout`. The out API then runs the legacy kernel in place
on the current stream. Topology checks still apply. Unset the variable or set
it to `0` and create a new `Buffer` to restore automatic selection. Both Python
methods pass `buffer.use_layout_opt` to the runtime on each call. Direct runtime
calls default to `use_layout_opt=True` when the argument is omitted.

The intranode histogram covers up to 4096 evenly partitioned experts. Larger
layouts use the legacy kernel. On the `comm_stream` path (`async_finish=True`,
`previous_event`, or `allocate_on_comm_stream=True`), `get_dispatch_layout` uses
the histogram only for `num_tokens <= 256` (single block, no scratch) and falls
back to the legacy kernel for larger token counts. For multiple blocks on the
current stream, one 64-bit slot per expert and per rank packs
the arrival count and the sum. In EP2 with 256 experts this is 2064 bytes per
active workspace. Each slot resets on its last contribution. The Buffer caches
one workspace keyed by stream and capture ID; a new graph initializes its own
workspace, so independent graphs and eager calls do not share counters.

## Reproduction

Build the baseline (`408affa`) and the optimized version separately for the same target
and rocSHMEM revision. Run the benchmark with the same test script and change
`PYTHONPATH` to the **parent** of each built `deep_ep` package. The script prints
its import path. Disable any application-level layout monkey patch.

```bash
export HIP_VISIBLE_DEVICES=4,5 OMP_NUM_THREADS=1
export PYTHONPATH=/path/to/baseline
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  tests/bench_dispatch_layout.py --tokens 3200 40 128 320 800 1600 3200 8192 3200 --rounds 9 --iters 400 --profile

export PYTHONPATH=/path/to/integrated
python tests/test_dispatch_layout.py
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  tests/bench_dispatch_layout.py --tokens 3200 40 128 320 800 1600 3200 8192 3200 \
  --standalone-lib /path/to/libdpep_opt.so --rounds 9 --iters 400 --profile \
  --require-no-regression
MASTER_PORT=29650 python tests/test_intranode.py --num-processes 2 \
  --num-tokens 3200 --hidden 2048 --num-experts 256 --num-topk 8
```

`event_us` includes host launch gaps and, for `api`, output allocations.
`cpu_us` is host submission time (no end synchronization). `kernel_us` is the
median device duration over 200 samples after 50 warmups per method inside
one profiler session, alternating AB/BA. `graph_us` is amortized over
32 layout operations per replay, not a single graph launch or a model latency.
The independent CPU reference counts duplicate expert IDs but deduplicates
rank and RDMA destinations per token. The unit test emulates nonlocal rank
counts on one device; it does not exercise cross-node transport.

## EP2 measurements (2026-12-15)

These measurements predate the topology guards. They used two gfx936 devices,
Python 3.12, PyTorch 2.13.0, HIP 7.2.26365, and SHCA-enabled rocSHMEM.
TopK=8, E=256. Times are microseconds per call, taking the
slower of the two rank medians for each column. All three implementations use
9 rounds × 400 calls. The standalone and integrated implementations run in
rotating order in the same processes. At 3200 tokens we repeat with three
inputs, taking the median across repetitions per rank before taking the max. Graph measurements use
20 replays per round. `S` = standalone `dpep_layout_v1`; `I` = integrated.

| Tokens | Original API | S API | I API | S out | I out | S graph | I graph | S kernel | I kernel |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 40 | 60.91 | 30.91 | 19.20 | 9.27 | 7.73 | 6.08 | 3.49 | 6.56 | 4.96 |
| 128 | 60.74 | 30.96 | 19.33 | 9.33 | 7.81 | 6.32 | 3.66 | 6.88 | 5.12 |
| 320 | 63.71 | 30.88 | 19.61 | 9.33 | 8.32 | 6.34 | 4.48 | 6.88 | 5.92 |
| 800 | 64.65 | 31.24 | 19.87 | 9.47 | 8.39 | 6.36 | 4.47 | 6.88 | 5.92 |
| 1600 | 81.43 | 31.14 | 19.64 | 9.42 | 8.20 | 6.37 | 4.51 | 6.88 | 5.76 |
| 3200 | 72.88 | 31.13 | 20.00 | 9.39 | 8.20 | 6.41 | 4.51 | 6.88 | 5.76 |
| 8192 | 122.46 | 33.93 | 23.03 | 14.35 | 13.26 | 6.72 | 4.85 | 7.04 | 5.92 |

For each of the 18 (rank, input) pairs the integrated time was no higher than
standalone in each matched category. At 3200 tokens, the original device kernel was
43.20 µs and its graph replay was 42.75 µs per layout. Host submission time
was 8.11 vs 9.31 µs with preallocation, 19.90 vs 31.00 µs with allocation.
These are layout timings, **not** an end-to-end model speedup. The default API
still allocates; use the out method to compare with a preallocated standalone
caller. A first call or a stream/graph change can incur initialization work.

Correctness coverage: 11 shapes × 3 routing patterns × 9 rank/mode configurations.
The allocating API is checked against the CPU reference in all cases. The out API
must match it for ordinary EP2/4/8 and raise for internode and normal MNVL.
Separate tests cover variable IPC widths, changing workspace sizes, invalid/overlapping
outputs, concurrent streams, event handoffs and two captured graphs with
changing inputs. The two-device intranode run passed all 24 BF16/FP8 cases at
3200 tokens, hidden=2048, E=256, TopK=8 using the computed layout for dispatch.

An earlier, separate-session profiler run had one 3200-token exception on
rank 0: 7.36 µs integrated vs 6.88 µs standalone, despite faster graph and API
times. The paired protocol above avoids always starting the profiler on only
one method. All three paired 3200-token repetitions passed the strict threshold
on both devices. Results characterize steady state, not worst-case latency.
