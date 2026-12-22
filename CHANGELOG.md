# Changelog

## Released

### Intranode dispatch layout

#### Changed

- `Buffer.get_dispatch_layout()` keeps its Python signature and return values. Eligible
  intranode calls use the single-pass HIP kernel `layout_histogram` by default for up to
  4,096 experts. The synchronous fast path runs on the current stream; calls with
  `async_finish=True`, `previous_event`, or `allocate_on_comm_stream=True` run on
  `comm_stream` and use `layout_histogram` only for `num_tokens <= 256` (larger inputs
  fall back to the legacy kernel). Standard internode and normal MNVL layouts keep the
  legacy kernel. Normal MNVL no longer rejects `get_dispatch_layout()` when the
  low-latency IPC group is smaller than the full rank group.
- Both layout APIs now reject `num_experts` values that are not positive multiples of
  the group size. They also reject incompatible variable-width IPC groups before launch.

#### Added

- `Buffer.get_dispatch_layout_out()` writes into caller-owned tensors on the current
  stream and returns `None`. It requires a single intranode IPC group of at most eight
  ranks, normal MNVL disabled, and `num_tokens_per_rdma_rank=None`.

  ```python
  per_rank, _, per_expert, mask, _ = buffer.get_dispatch_layout(topk_idx, num_experts)
  # Finish consuming the previous results before reusing them for the same shape.
  buffer.get_dispatch_layout_out(next_topk_idx, num_experts, per_rank, None, per_expert, mask)
  ```

  Outputs must be contiguous, non-overlapping, and on the input device. The caller
  must synchronize consumers on other streams before overwriting the outputs.
- Set `DEEP_EP_DISABLE_LAYOUT_OPT=1` before constructing `Buffer` to force the legacy
  kernel. Leave it unset or set it to `0` for automatic selection. To switch an existing
  buffer, set `buffer.use_layout_opt` to `False` or `True`. Disabling the optimization
  preserves the out API's in-place, current-stream behavior and all topology checks.

#### Compatibility

Rebuild the native extension with the updated Python package. The `Buffer` constructor
is unchanged. Both native layout methods accept a trailing `use_layout_opt=True`
argument, so existing direct calls can omit it.

See [dispatch layout tests and benchmarks](tests/dispatch_layout.md) for examples and measurements.
