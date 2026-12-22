// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "buffer.cuh"
#include "configs.cuh"
#include "hip/hip_runtime.h"
#include "launch.cuh"
#include "utils.cuh"

namespace deep_ep {

namespace intranode {

template <int kNumRanks, int kNumThreads>
__global__ void
notify_dispatch(const int *num_tokens_per_rank, int *moe_recv_counter_mapped,
                const int *num_tokens_per_expert, int *moe_recv_expert_counter_mapped,
                int64_t *moe_recv_tokens_per_experts, int num_experts, int num_tokens,
                int num_channels, const bool *is_token_in_rank, int *channel_prefix_matrix,
                int *rank_prefix_matrix_copy, int num_memset_int, int expert_alignment,
                void **buffer_ptrs, int **barrier_signal_ptrs, int rank,
                // Atomic slot cursors, pre-seeded with each local expert's first row; seeded
                // here on the comm stream, before the dispatch kernel consumes them.
                int *scatter_counters,
                // With drop_on_overflow: exclusive row limit per expert (start + kept tokens);
                // routes that would land at or past it are dropped by the receiver.
                int *scatter_limits, int *scatter_stats, int scatter_capacity,
                // Dispatch fills only rows that receive a token; alignment padding would keep
                // stale memory, so pre-fill -1 here (same stream, one launch earlier).
                int *scatter_m_indices, int scatter_m_indices_len) {
    auto sm_id     = static_cast<int>(blockIdx.x);
    auto thread_id = static_cast<int>(threadIdx.x), num_threads = static_cast<int>(blockDim.x);
    auto lane_id = thread_id % kWarpSize, warp_id = thread_id / kWarpSize,
         num_warps = num_threads / kWarpSize;

    if (sm_id == 0) {
        // Barrier first
        barrier_block<kNumRanks, true>(barrier_signal_ptrs, rank);

        // After this block:
        //  - `per_rank_buffer[rank][i, j]` means the number of tokens from rank i to rank j
        //  - `per_expert_buffer[rank][i, j]` means the number of tokens from rank i to local expert
        //  j
        int num_experts_per_rank = num_experts / kNumRanks;
        if (thread_id < kNumRanks) {
            auto per_rank_buffer = static_cast<int *>(buffer_ptrs[thread_id]);
            per_rank_buffer[rank * kNumRanks + thread_id] = num_tokens_per_rank[thread_id];
        }
        // Every thread takes a strided share of the `kNumRanks * num_experts_per_rank` expert
        // counts. `idx = dst * num_experts_per_rank + i` is also the index into
        // `num_tokens_per_expert`, and neighbouring threads write neighbouring slots of the same
        // peer's `per_expert_buffer`.
        for (int idx = thread_id; idx < kNumRanks * num_experts_per_rank; idx += num_threads) {
            const int dst = idx / num_experts_per_rank, i = idx - dst * num_experts_per_rank;
            auto per_expert_buffer = static_cast<int *>(buffer_ptrs[dst]) + kNumRanks * kNumRanks;
            per_expert_buffer[rank * num_experts_per_rank + i] = num_tokens_per_expert[idx];
        }

        // Wait for all ranks to be finished
        barrier_block<kNumRanks>(barrier_signal_ptrs, rank);

        // Sum per-rank counts and return to CPU
        // Also pre-compute the prefix sum for data sending
        auto local_per_rank_buffer = static_cast<int *>(buffer_ptrs[rank]);
        if (thread_id < kNumRanks) {
#pragma unroll
            for (int i = 1; i < kNumRanks; ++i)
                local_per_rank_buffer[i * kNumRanks + thread_id] +=
                    local_per_rank_buffer[(i - 1) * kNumRanks + thread_id];
            if (thread_id == rank)
                *moe_recv_counter_mapped =
                    local_per_rank_buffer[(kNumRanks - 1) * kNumRanks + rank];
        }

        // Sum per-experts counts and return to CPU
        auto local_per_expert_buffer = local_per_rank_buffer + kNumRanks * kNumRanks;
        // Stash the aligned counts in shared memory: `moe_recv_expert_counter_mapped` is
        // host-mapped, and a device read would go over PCIe.
        constexpr int kMaxLocalExpertsForScatter = NUM_MAX_LOCAL_EXPERTS_FOR_SCATTER;
        __shared__ int shared_aligned_counts[kMaxLocalExpertsForScatter];
        // Unaligned counts, so the drop rule can report valid tokens separately from padded rows.
        __shared__ int shared_raw_counts[kMaxLocalExpertsForScatter];
        __shared__ int shared_chunk_sums[kNumThreads];
        for (int e = thread_id; e < num_experts_per_rank; e += num_threads) {
            int sum = 0;
#pragma unroll
            for (int i = 0; i < kNumRanks; ++i)
                sum += local_per_expert_buffer[i * num_experts_per_rank + e];
            const int raw = sum;
            sum = (sum + expert_alignment - 1) / expert_alignment * expert_alignment;
            // With drop_on_overflow the published count is the truncated grant, written further
            // down by one thread. Publishing the untruncated value here would let the host's
            // "all non-negative" poll succeed before the truncation is known.
            if (scatter_limits == nullptr) {
                moe_recv_expert_counter_mapped[e] = sum;
                moe_recv_tokens_per_experts[e]    = sum;
            }
            if (scatter_counters != nullptr) {
                // Guards the store on the next line, so it has to be evaluated by the storing
                // thread rather than once by thread 0 after the barrier.
                EP_DEVICE_ASSERT(num_experts_per_rank <= kMaxLocalExpertsForScatter);
                shared_aligned_counts[e] = sum;
                shared_raw_counts[e]     = raw;
            }
        }
        __syncthreads();
        // Exclusive scan of the aligned counts into `scatter_counters`. Each thread owns one
        // contiguous chunk of experts (a single expert while `num_experts_per_rank <= num_threads`),
        // so the serial part is a chunk-sized loop plus a sum over the earlier threads' chunks.
        // `scatter_counters` is a kernel argument, so the whole block takes this branch together
        // and the `__syncthreads()` inside it is safe.
        if (scatter_counters != nullptr and scatter_limits == nullptr) {
            EP_DEVICE_ASSERT(num_threads == kNumThreads);
            const int chunk       = (num_experts_per_rank + num_threads - 1) / num_threads;
            const int chunk_begin = min(thread_id * chunk, num_experts_per_rank);
            const int chunk_end   = min(chunk_begin + chunk, num_experts_per_rank);
            int       chunk_sum   = 0;
            for (int i = chunk_begin; i < chunk_end; ++i)
                chunk_sum += shared_aligned_counts[i];
            shared_chunk_sums[thread_id] = chunk_sum;
            __syncthreads();
            int acc = 0;
            for (int t = 0; t < thread_id; ++t)
                acc += shared_chunk_sums[t];
            for (int i = chunk_begin; i < chunk_end; ++i) {
                scatter_counters[i] = acc;
                acc += shared_aligned_counts[i];
            }
        }
        if (scatter_counters != nullptr and scatter_limits != nullptr) {
            // drop_on_overflow: blocks stay in expert order. An expert is granted its full aligned
            // block while it fits; otherwise it is granted the largest multiple of
            // `expert_alignment` that still fits, and experts after the capacity runs out get
            // nothing. One thread walks the (at most NUM_MAX_LOCAL_EXPERTS) experts so the
            // cumulative total and the grants stay consistent.
            if (thread_id == 0) {
                int acc = 0;
                for (int e = 0; e < num_experts_per_rank; ++e) {
                    const int need    = shared_aligned_counts[e];
                    const int raw     = shared_raw_counts[e];
                    int       grant   = 0;
                    if (acc + need <= scatter_capacity) {
                        grant = need;
                    } else {
                        const int rem = scatter_capacity - acc;
                        grant = rem >= expert_alignment
                                    ? rem / expert_alignment * expert_alignment
                                    : 0;
                    }
                    // Valid rows are the unaligned count, capped by what was granted.
                    const int kept = min(raw, grant);
                    scatter_counters[e] = acc;
                    scatter_limits[e]   = acc + kept;
                    // The counts returned to the host and to the grouped GEMM must describe the
                    // rows that actually exist in the fixed buffer, not the untruncated demand.
                    // The host polls this array for "all non-negative", so it is the last thing
                    // published for each expert: the row limits above must be visible first.
                    memory_fence_gpu();
                    moe_recv_expert_counter_mapped[e] = grant;
                    moe_recv_tokens_per_experts[e]    = grant;
                    if (scatter_stats != nullptr) {
                        scatter_stats[e]                          = acc;   // first row
                        scatter_stats[num_experts_per_rank + e]   = kept;  // valid tokens
                        scatter_stats[2 * num_experts_per_rank + e] = grant; // padded rows
                        scatter_stats[3 * num_experts_per_rank + e] = need;  // required rows
                    }
                    acc += grant;
                }
            }
        }
        // Counters hold absolute row starts (in-place scan semantics); do not zero them.
        // -1 is the grouped GEMM's skip marker; dispatch overwrites the rows it fills.
        if (scatter_m_indices != nullptr) {
            for (int i = thread_id; i < scatter_m_indices_len; i += num_threads)
                scatter_m_indices[i] = -1;
        }
        __syncthreads();

// Copy rank size prefix matrix to another tensor
#pragma unroll
        for (int i = thread_id; i < kNumRanks * kNumRanks; i += num_threads)
            rank_prefix_matrix_copy[i] = local_per_rank_buffer[i];

// Extra memset for later communication queue
#pragma unroll
        for (int i = thread_id; i < num_memset_int; i += num_threads)
            local_per_expert_buffer[i] = 0;

        // Barrier
        barrier_block<kNumRanks>(barrier_signal_ptrs, rank);
    } else {
        int dst_rank = sm_id - 1;
        for (int channel_id = warp_id; channel_id < num_channels; channel_id += num_warps) {
            int token_start_idx, token_end_idx;
            get_channel_task_range(num_tokens, num_channels, channel_id, token_start_idx,
                                   token_end_idx);

            // Iterate over tokens
            int count = 0;
            for (int64_t i = token_start_idx + lane_id; i < token_end_idx; i += kWarpSize)
                count += is_token_in_rank[i * kNumRanks + dst_rank];
            count = warp_reduce_sum(count);
            if (lane_id == 0)
                channel_prefix_matrix[dst_rank * num_channels + channel_id] = count;
        }
        __syncthreads();

        // Pre-compute prefix sum for all channels
        if (thread_id == 0) {
#pragma unroll
            for (int i = 1; i < num_channels; ++i)
                channel_prefix_matrix[dst_rank * num_channels + i] +=
                    channel_prefix_matrix[dst_rank * num_channels + i - 1];
        }
    }
}

void notify_dispatch(const int *num_tokens_per_rank, int *moe_recv_counter_mapped, int num_ranks,
                     const int *num_tokens_per_expert, int *moe_recv_expert_counter_mapped,
                     int64_t *moe_recv_tokens_per_experts, int num_experts, int num_tokens,
                     const bool *is_token_in_rank, int *channel_prefix_matrix,
                     int *rank_prefix_matrix_copy, int num_memset_int, int expert_alignment,
                     void **buffer_ptrs, int **barrier_signal_ptrs, int rank, hipStream_t stream,
                     int num_channels, int *scatter_counters, int *scatter_limits,
                     int *scatter_stats, int scatter_capacity,
                     int *scatter_m_indices, int scatter_m_indices_len) {
#define NOTIFY_DISPATCH_LAUNCH_CASE(ranks)                                                         \
    LAUNCH_KERNEL_NON_COOPERATIVE(&cfg, (notify_dispatch<ranks, kNumThreads>), num_tokens_per_rank,               \
                                  moe_recv_counter_mapped, num_tokens_per_expert,                  \
                                  moe_recv_expert_counter_mapped, moe_recv_tokens_per_experts,     \
                                  num_experts, num_tokens, num_channels, is_token_in_rank,         \
                                  channel_prefix_matrix, rank_prefix_matrix_copy, num_memset_int,  \
                                  expert_alignment, buffer_ptrs, barrier_signal_ptrs, rank,        \
                                  scatter_counters, scatter_limits, scatter_stats,                  \
                                  scatter_capacity, scatter_m_indices,                               \
                                  scatter_m_indices_len);                                           \
    break

    constexpr int kNumThreads = 128;
    EP_HOST_ASSERT(num_experts % num_ranks == 0);
    // The per-expert reduction strides over `num_threads`, so the local expert count is no longer
    // bounded by the block size; it is bounded by `NUM_MAX_LOCAL_EXPERTS` (host-mapped counters).
    EP_HOST_ASSERT(num_experts / num_ranks <= NUM_MAX_LOCAL_EXPERTS);
    EP_HOST_ASSERT(num_ranks <= kNumThreads);

    SETUP_LAUNCH_CONFIG(1 + num_ranks, kNumThreads, stream);
    SWITCH_RANKS(NOTIFY_DISPATCH_LAUNCH_CASE);
#undef NOTIFY_DISPATCH_LAUNCH_CASE
}

template <int kNumRanks>
__global__ void cached_notify_dispatch(const int *rank_prefix_matrix, int num_memset_int,
                                       void **buffer_ptrs, int **barrier_signal_ptrs, int rank) {
    // A simplified version for cached handles
    barrier_block<kNumRanks, true>(barrier_signal_ptrs, rank);

    // Copy and clean
    auto thread_id = static_cast<int>(threadIdx.x), num_threads = static_cast<int>(blockDim.x);
    auto ptr = static_cast<int *>(buffer_ptrs[rank]);
#pragma unroll
    for (int i = thread_id; i < kNumRanks * kNumRanks; i += num_threads)
        ptr[i] = rank_prefix_matrix[i];
#pragma unroll
    for (int i = thread_id; i < num_memset_int; i += num_threads)
        ptr[kNumRanks * kNumRanks + i] = 0;

    // Barrier after cleaning
    barrier_block<kNumRanks>(barrier_signal_ptrs, rank);
}

void cached_notify_dispatch(const int *rank_prefix_matrix, int num_memset_int, void **buffer_ptrs,
                            int **barrier_signal_ptrs, int rank, int num_ranks,
                            hipStream_t stream) {
#define CACHED_NOTIFY_DISPATCH_LAUNCH_CASE(ranks)                                                  \
    LAUNCH_KERNEL_NON_COOPERATIVE(&cfg, cached_notify_dispatch<ranks>, rank_prefix_matrix,         \
                                  num_memset_int, buffer_ptrs, barrier_signal_ptrs, rank);         \
    break

    SETUP_LAUNCH_CONFIG(1, 256, stream);
    SWITCH_RANKS(CACHED_NOTIFY_DISPATCH_LAUNCH_CASE);
#undef CACHED_NOTIFY_DISPATCH_LAUNCH_CASE
}

template <int kNumRanks, int kNumThreads, bool kSuperNode>
__global__ void __launch_bounds__(kNumThreads, 1)
    dispatch(int4 *recv_x, float *recv_x_scales, int *recv_src_idx, int64_t *recv_topk_idx,
             float *recv_topk_weights, int *recv_channel_offset, int *send_head, const int4 *x,
             const float *x_scales, const int64_t *topk_idx, const float *topk_weights,
             const bool *is_token_in_rank, const int *channel_prefix_matrix, int num_tokens,
             int num_worst_tokens, int hidden_int4, int num_topk, int num_experts, int num_scales,
             int scale_token_stride, int scale_hidden_stride, void **buffer_ptrs, int rank,
             int num_max_send_tokens, int num_recv_buffer_tokens,
             // Non-null `scatter_x`: the receive side writes the expert-major layout instead of
             // the token-ordered `recv_x`. `scatter_rows` bounds the atomic-produced destinations.
             int4 *scatter_x, int scatter_rows, float *scatter_x_scales,
             // One float per expert-major row, written alongside the row itself. Padding rows are
             // zeroed by the host before the launch, so only routes that landed write here.
             float *scatter_topk_weights, int *scatter_output_index,
             int *scatter_m_indices, int *scatter_counters,
             // Non-null `scatter_limits`: drop_on_overflow. Each local expert's routes may only
             // claim rows below its exclusive limit; a route that finds no room is dropped.
             int *scatter_limits, int scatter_topk) {
    const auto num_sms = static_cast<int>(gridDim.x), sm_id = static_cast<int>(blockIdx.x);
    constexpr int kGroupSize = kSuperNode ? (kNumRanks == 40 ? 16 : kEmulatedWarpSize) : kWarpSize;
    EP_STATIC_ASSERT(kNumThreads % kNumRanks == 0 and (kNumThreads / kNumRanks) % kGroupSize == 0,
                     "A rank's threads must be whole subgroups");
    const auto thread_id = static_cast<int>(threadIdx.x);
    const auto lane_id = thread_id % kGroupSize;
    const bool is_sender = sm_id % 2 == 0;
    EP_DEVICE_ASSERT(num_sms % 2 == 0);
    // Fused receive scatter uses this specialization's subgroup width for
    // row copies, scale copies, and destination broadcasts alike.

    // Several warps are response for a single rank
    const auto num_threads_per_rank = kNumThreads / kNumRanks;
    const auto num_channels         = num_sms / 2;
    const auto responsible_rank     = (static_cast<int>(thread_id)) / num_threads_per_rank;
    // Even-numbered blocks for sending, odd-numbered blocks for receiving.
    const auto responsible_channel = sm_id / 2;

    int num_experts_per_rank = num_experts / kNumRanks;
    EP_DEVICE_ASSERT(num_experts_per_rank > 0 or num_topk == 0);
    EP_DEVICE_ASSERT(num_topk <= kGroupSize);
    EP_DEVICE_ASSERT((topk_idx == nullptr) == (topk_weights == nullptr));
    EP_DEVICE_ASSERT((recv_topk_idx == nullptr) == (recv_topk_weights == nullptr));

    // Calculate pointers by the specific layout
    // `rank_prefix_matrix`: kNumRanks * kNumRanks * sizeof(int)
    auto ptr = reinterpret_cast<void *>(
        static_cast<int8_t *>(buffer_ptrs[is_sender ? responsible_rank : rank]) +
        kNumRanks * kNumRanks * sizeof(int));
    int  target_rank         = is_sender ? rank : responsible_rank;
    auto num_channels_total  = num_channels * kNumRanks;
    auto channel_rank_offset = responsible_channel * kNumRanks + target_rank;

    // Channel buffer metadata
    // Senders are responsible for tails, and receivers are responsible for heads
    // Stored on the receiver side
    // The retired signals are actually boolean flags, but to align with 16 bytes, we make it
    // `int64_t` `start_offset`: kNumChannels * kNumRanks * sizeof(int) `end_offset`: kNumChannels *
    // kNumRanks * sizeof(int) `head_idx`: kNumChannels * kNumRanks * sizeof(int) `tail_idx`:
    // kNumChannels * kNumRanks * sizeof(int)
    auto channel_start_offset = Buffer<int>(ptr, num_channels_total, channel_rank_offset);
    auto channel_end_offset   = Buffer<int>(ptr, num_channels_total, channel_rank_offset);
    auto channel_head_idx     = Buffer<int>(ptr, num_channels_total, channel_rank_offset);
    auto channel_tail_idx     = Buffer<int>(ptr, num_channels_total, channel_rank_offset);

    // Channel data buffers, stored on the receiver side
    // `x_buffers`: kNumChannels * kNumRanks * num_recv_buffer_tokens * hidden_int4 * sizeof(int4)
    // `src_idx_buffers`: kNumChannels * kNumRanks * num_recv_buffer_tokens * sizeof(int)
    // `topk_idx_buffers`: kNumChannels * kNumRanks * num_recv_buffer_tokens * num_topk *
    // sizeof(int64_t) `topk_weights_buffers`: kNumChannels * kNumRanks * num_recv_buffer_tokens *
    // num_topk * sizeof(float) `x_scales_buffers`: kNumChannels * kNumRanks *
    // num_recv_buffer_tokens * num_scales * sizeof(float)
    // Force 64-bit for the element-count/offset expressions: EP32's x-region alone is ~3.5GB,
    // and the product `num_channels_total * num_recv_buffer_tokens * hidden_int4` is close to the
    // 32-bit limit, so compute it in int64 to stay safe for larger token/hidden configs.
    const int64_t num_recv_buffer_tokens64 = num_recv_buffer_tokens;
    auto channel_x_buffers =
        Buffer<int4>(ptr, num_channels_total * num_recv_buffer_tokens64 * hidden_int4,
                     channel_rank_offset * num_recv_buffer_tokens64 * hidden_int4);
    auto channel_src_idx_buffers = Buffer<int>(ptr, num_channels_total * num_recv_buffer_tokens64,
                                               channel_rank_offset * num_recv_buffer_tokens64);
    auto channel_topk_idx_buffers =
        Buffer<int64_t>(ptr, num_channels_total * num_recv_buffer_tokens64 * num_topk,
                        channel_rank_offset * num_recv_buffer_tokens64 * num_topk);
    auto channel_topk_weights_buffers =
        Buffer<float>(ptr, num_channels_total * num_recv_buffer_tokens64 * num_topk,
                      channel_rank_offset * num_recv_buffer_tokens64 * num_topk);
    auto channel_x_scales_buffers =
        Buffer<float>(ptr, num_channels_total * num_recv_buffer_tokens64 * num_scales,
                      channel_rank_offset * num_recv_buffer_tokens64 * num_scales);

    __shared__ PeerGroupBarrier<kNumRanks> peer_barrier;
    peer_barrier.init(thread_id);
    __syncthreads();

    if (is_sender) {
        // Workers for sending
        constexpr int num_send_warps          = kNumThreads / kGroupSize;
        constexpr int num_send_warps_per_rank = num_send_warps / kNumRanks;
        const auto    send_thread_id          = thread_id;
        const auto    send_warp_id_in_rank = send_thread_id % num_threads_per_rank / kGroupSize;
        EP_DEVICE_ASSERT(num_send_warps % kNumRanks == 0);

        // Send offset by `-value - 1`, e.g. 0 -> -1, 1 -> -2
        // NOTES: this is for distinguishing zero tokens
        if (lane_id == 0 and send_warp_id_in_rank == 0) {
            int value = responsible_channel > 0
                            ? channel_prefix_matrix[responsible_rank * num_channels +
                                                    responsible_channel - 1]
                            : 0;
            st_relaxed_sys_global(channel_start_offset.buffer(), -value - 1);
            value = channel_prefix_matrix[responsible_rank * num_channels + responsible_channel];
            st_relaxed_sys_global(channel_end_offset.buffer(), -value - 1);
        }
        syncwarp();

        // Get tasks
        int token_start_idx, token_end_idx;
        get_channel_task_range(num_tokens, num_channels, responsible_channel, token_start_idx,
                               token_end_idx);

        // Iterate over all tokens and send by chunks
        int cached_channel_tail_idx = 0;
        for (int64_t token_idx = token_start_idx; token_idx < token_end_idx;) {
            // Check destination queue emptiness, or wait a buffer to be released (rare cases)
            // NOTES: the head index received by different warps may not be the same
            auto start_time = clock64();
            while (lane_id == 0) {
                // NOTES: we only consider the worst case, because counting the real numbers are
                // time-consuming
                int num_used_slots =
                    cached_channel_tail_idx - ld_volatile_global(channel_head_idx.buffer());
                if (num_recv_buffer_tokens - num_used_slots >= num_max_send_tokens)
                    break;

                // Rare cases to loop again
                if (clock64() - start_time > NUM_TIMEOUT_CYCLES) {
                    printf(
                        "DeepEP timeout for dispatch senders, rank %d, responsible_channel = %d\n",
                        rank, responsible_channel);
                    trap();
                }
            }
            syncwarp();

            int chunk_token_idx = 0;
            while (chunk_token_idx < num_max_send_tokens and token_idx < token_end_idx) {
                // NOTES: for the same token, the warp assigned to save `send_head` may be different
                // from the warp assigned to send the following data
                if (lane_id == 0 and token_idx % num_send_warps_per_rank == send_warp_id_in_rank)
                    send_head[token_idx * kNumRanks + responsible_rank] =
                        is_token_in_rank[token_idx * kNumRanks + responsible_rank]
                            ? cached_channel_tail_idx
                            : -1;

                // Skip if not selected
                if (not is_token_in_rank[token_idx * kNumRanks + responsible_rank]) {
                    token_idx++;
                    continue;
                }

                // Get an empty slot
                int dst_slot_idx = (cached_channel_tail_idx++) % num_recv_buffer_tokens;
                if (cached_channel_tail_idx % num_send_warps_per_rank == send_warp_id_in_rank) {
                    // Copy data
                    auto shifted_channel_x_buffers =
                        channel_x_buffers.buffer() + dst_slot_idx * hidden_int4;
                    auto shifted_x = x + token_idx * hidden_int4;
                    if constexpr (kSuperNode) {
                        if constexpr (kNumRanks == 40) {
                            for (int i = lane_id; i < hidden_int4; i += kGroupSize)
                                st_na_global(shifted_channel_x_buffers + i, __ldg(shifted_x + i));
                        } else {
                            UNROLLED_WARP_COPY_EMULATED(2, lane_id, hidden_int4,
                                                       shifted_channel_x_buffers, shifted_x, __ldg,
                                                       st_na_global);
                        }
                    } else {
                        UNROLLED_WARP_COPY(2, lane_id, hidden_int4, shifted_channel_x_buffers,
                                           shifted_x, __ldg, st_na_global);
                    }

                    // Copy source index
                    if (lane_id == 0)
                        channel_src_idx_buffers[dst_slot_idx] = static_cast<int>(token_idx);

                    // Copy `topk_idx` and `topk_weights` with transformed index
                    if (lane_id < num_topk) {
                        // Top-k index
                        int recv_expert_begin = responsible_rank * num_experts_per_rank,
                            recv_expert_end   = (responsible_rank + 1) * num_experts_per_rank;
                        auto idx_value        = __ldg(topk_idx + token_idx * num_topk + lane_id);
                        idx_value = (idx_value >= recv_expert_begin and idx_value < recv_expert_end)
                                        ? idx_value - recv_expert_begin
                                        : -1;
                        channel_topk_idx_buffers[dst_slot_idx * num_topk + lane_id] = idx_value;

                        // Top-k weights
                        auto weight_value = __ldg(topk_weights + token_idx * num_topk + lane_id);
                        weight_value      = (idx_value >= 0) ? weight_value : 0.0f;
                        channel_topk_weights_buffers[dst_slot_idx * num_topk + lane_id] =
                            weight_value;
                    }

// Copy `x_scales`
#pragma unroll
                    for (int i = lane_id; i < num_scales; i += kGroupSize) {
                        auto offset = token_idx * scale_token_stride + i * scale_hidden_stride;
                        channel_x_scales_buffers[dst_slot_idx * num_scales + i] =
                            __ldg(x_scales + offset);
                    }
                }

                // Move token index
                chunk_token_idx++, token_idx++;
            }

            // Move tail index
            // NOTES: here all warps should share the same new tail
            peer_barrier.template arrive_and_wait<kGroupSize>(responsible_rank,
                                                              num_send_warps_per_rank);
            if (send_warp_id_in_rank == 0 and lane_id == 0)
                st_relaxed_sys_global(channel_tail_idx.buffer(), cached_channel_tail_idx);
        }
    } else {
        // Workers for receiving and copying into buffer
        constexpr int num_recv_warps          = kNumThreads / kGroupSize;
        constexpr int num_recv_warps_per_rank = num_recv_warps / kNumRanks;
        const auto    recv_thread_id          = thread_id;
        const auto    recv_thread_id_in_rank  = recv_thread_id % num_threads_per_rank;
        const auto    recv_warp_id_in_rank    = recv_thread_id_in_rank / kGroupSize;
        EP_DEVICE_ASSERT(recv_thread_id >= 0 and num_recv_warps % kNumRanks == 0);

        // Calculate offset first
        auto rank_prefix_matrix = static_cast<int *>(buffer_ptrs[rank]);
        int  rank_offset        = responsible_rank > 0
                                      ? rank_prefix_matrix[(responsible_rank - 1) * kNumRanks + rank]
                                      : 0;

        // Receive channel offset
        int total_offset, num_tokens_to_recv;
        while (lane_id == 0 and
               (total_offset = ld_volatile_global(channel_start_offset.buffer())) == 0)
            ;
        while (lane_id == 0 and
               (num_tokens_to_recv = ld_volatile_global(channel_end_offset.buffer())) == 0)
            ;
        if (lane_id == 0) {
            total_offset = -total_offset - 1, num_tokens_to_recv = -num_tokens_to_recv - 1;
            if (recv_warp_id_in_rank == 0)
                recv_channel_offset[responsible_rank * num_channels + responsible_channel] =
                    total_offset;
            num_tokens_to_recv -= total_offset;
        }
        total_offset = shfl_sync(total_offset, 0, kGroupSize);
        total_offset += rank_offset;
        num_tokens_to_recv = shfl_sync(num_tokens_to_recv, 0, kGroupSize);

        // num_worst_tokens is a host-computed hard capacity; assert the channel's full
        // destination interval so a stale bound fails loudly instead of VMFaulting.
        if (num_worst_tokens > 0) {
            EP_DEVICE_ASSERT(total_offset >= 0);
            EP_DEVICE_ASSERT(num_tokens_to_recv >= 0);
            EP_DEVICE_ASSERT(total_offset + num_tokens_to_recv <= num_worst_tokens);
        }

        // Shared tail indices for different warps
        __shared__ volatile int shared_channel_tail_idx[kNumRanks];

        auto start_time              = clock64();
        int  cached_channel_head_idx = 0, cached_channel_tail_idx = 0;
        while (num_tokens_to_recv > 0) {
            // NOTES: unlike the sender, the receiver must ensure that the tail indices hold by
            // different warps are the same
            while (recv_thread_id_in_rank == 0) {
                cached_channel_tail_idx = ld_relaxed_sys_global(channel_tail_idx.buffer());

                // Ready to copy
                if (cached_channel_head_idx != cached_channel_tail_idx) {
                    shared_channel_tail_idx[responsible_rank] = cached_channel_tail_idx;
                    break;
                }

                // Timeout check
                if (clock64() - start_time > NUM_TIMEOUT_CYCLES) {
                    printf("DeepEP timeout for dispatch receivers, rank %d, responsible_channel = "
                           "%d, tokens remained: %d\n",
                           rank, responsible_channel, num_tokens_to_recv);
                    trap();
                }
            }

            // Synchronize queue tail
            peer_barrier.template arrive_and_wait<kGroupSize>(responsible_rank,
                                                              num_recv_warps_per_rank);
            cached_channel_tail_idx = shared_channel_tail_idx[responsible_rank];

            // Copy data
            int num_recv_tokens = cached_channel_tail_idx - cached_channel_head_idx;
            if (scatter_x == nullptr) {
                for (int chunk_idx = recv_warp_id_in_rank; chunk_idx < num_recv_tokens;
                     chunk_idx += num_recv_warps_per_rank) {
                    int token_idx_in_buffer =
                        (cached_channel_head_idx + chunk_idx) % num_recv_buffer_tokens;
                    auto shifted_buffer_x_int4 =
                        channel_x_buffers.buffer() + token_idx_in_buffer * hidden_int4;
                    auto shifted_recv_x_int4 =
                        recv_x + static_cast<int64_t>(total_offset + chunk_idx) * hidden_int4;
                    if constexpr (kSuperNode) {
                        if constexpr (kNumRanks == 40) {
                            for (int i = lane_id; i < hidden_int4; i += kGroupSize)
                                st_na_global(shifted_recv_x_int4 + i,
                                             ld_nc_global(shifted_buffer_x_int4 + i));
                        } else {
                            UNROLLED_WARP_COPY_EMULATED(2, lane_id, hidden_int4, shifted_recv_x_int4,
                                                       shifted_buffer_x_int4, ld_nc_global,
                                                       st_na_global);
                        }
                    } else {
                        UNROLLED_WARP_COPY(2, lane_id, hidden_int4, shifted_recv_x_int4,
                                           shifted_buffer_x_int4, ld_nc_global, st_na_global);
                    }
                }
            } else {
                // Scatter straight into the expert-major layout; the token-ordered `recv_x` is
                // deliberately not written (its only consumer was ep_scatter, replaced here).

                // Slot order within an expert block is atomicAdd-nondeterministic -- safe:
                // rows are GEMM-independent and scatter_output_index records the placement.
                const bool is_scatter_replay = (scatter_counters == nullptr);
                for (int chunk_idx = recv_warp_id_in_rank; chunk_idx < num_recv_tokens;
                     chunk_idx += num_recv_warps_per_rank) {
                    int token_idx_in_buffer =
                        (cached_channel_head_idx + chunk_idx) % num_recv_buffer_tokens;
                    auto shifted_buffer_x_int4 =
                        channel_x_buffers.buffer() + token_idx_in_buffer * hidden_int4;
                    const int64_t recv_row = static_cast<int64_t>(total_offset + chunk_idx);
                    // Load the row once into registers and replay it to every destination:
                    // ld_nc_global is nontemporal, so per-expert repeats were real traffic.

                    // Both subgroup widths stage up to 256 int4 values per row
                    // (w8a8 hidden=4096); wider rows take the copy fallback below.
                    constexpr int kScatterRegInt4 = kSuperNode ? 8 : 4;
                    const bool scatter_use_reg = (hidden_int4 <= kScatterRegInt4 * kGroupSize);
                    int4 scatter_row_reg[kScatterRegInt4];
                    if (scatter_use_reg) {
                    #pragma unroll
                        for (int r = 0; r < kScatterRegInt4; ++r) {
                            const int i4 = lane_id + r * kGroupSize;
                            if (i4 < hidden_int4)
                                scatter_row_reg[r] = ld_nc_global(shifted_buffer_x_int4 + i4);
                        }
                    }
                    // Resolve all scatter_topk destinations in one lane-parallel pass (lane k owns
                    // topk k), then replay: no per-destination dependent loads or scale re-reads.
                    constexpr int kScatterRegScales = 4;
                    const bool scatter_sc_reg_ok = (num_scales <= kScatterRegScales * kGroupSize);
                    float scatter_sc_reg[kScatterRegScales];
                    if (scatter_sc_reg_ok) {
                    #pragma unroll
                        for (int r = 0; r < kScatterRegScales; ++r) {
                            const int is = lane_id + r * kGroupSize;
                            if (is < num_scales)
                                scatter_sc_reg[r] = ld_nc_global(channel_x_scales_buffers.buffer() +
                                                                token_idx_in_buffer * num_scales + is);
                        }
                    }
                    int   my_dst = -1;
                    // This lane owns route k, so its routing weight is already in the channel
                    // buffer; broadcast it to the lanes that copy the row.
                    float my_weight = 0.0f;
                    if (is_scatter_replay) {
                        // Cached path: read destination row from the forward-generated index.
                        if (lane_id < scatter_topk) {
                            my_dst = scatter_output_index[recv_row * scatter_topk + lane_id];
                        }
                    } else {
                        // The sender only stages top-k weights on the forward path, where the
                        // caller declared them; a replay has none to place.
                        if (scatter_topk_weights != nullptr and lane_id < num_topk)
                            my_weight = ld_nc_global(channel_topk_weights_buffers.buffer() +
                                                     token_idx_in_buffer * num_topk + lane_id);
                        // Forward path: allocate a destination row per route. With
                        // `scatter_limits` the claim is bounded by the expert's granted block,
                        // so an overflow drops this route only -- tokens routed to other experts
                        // keep their own rows.
                        int my_expert = -1;
                        if (lane_id < num_topk) {
                            my_expert = ld_nc_global(channel_topk_idx_buffers.buffer() +
                                                     token_idx_in_buffer * num_topk + lane_id);
                            if (my_expert >= 0) {
                                if (scatter_limits != nullptr) {
                                    const int limit = ld_relaxed_global(scatter_limits + my_expert);
                                    int       old   = ld_relaxed_global(scatter_counters + my_expert);
                                    while (true) {
                                        if (old >= limit) {
                                            my_dst = -1;
                                            break;
                                        }
                                        const int assumed =
                                            atomicCAS(scatter_counters + my_expert, old, old + 1);
                                        if (assumed == old) {
                                            my_dst = old;
                                            break;
                                        }
                                        old = assumed;
                                    }
                                } else {
                                    my_dst = atomicAdd(scatter_counters + my_expert, 1);
                                    // The atomic result is otherwise unbounded; guard undersized scatter_x.
                                    EP_DEVICE_ASSERT(my_dst >= 0 and my_dst < scatter_rows);
                                }
                            }
                            scatter_output_index[recv_row * num_topk + lane_id] = my_dst;
                        }
                        // Store expert_local for m_indices only in forward path.
                        const int topk_limit = num_topk;
                        for (int k = 0; k < topk_limit; ++k) {
                            const int expert_local = shfl_sync(my_expert, k, kGroupSize);
                            const int dst_row      = shfl_sync(my_dst, k, kGroupSize);
                            // The broadcast runs on every lane of the subgroup before the store is
                            // predicated on lane 0: a shuffle whose source lane never executes it
                            // is undefined, even when only the result on lane 0 is used.
                            const float route_weight = shfl_sync(my_weight, k, kGroupSize);
                            // A dropped route has a valid expert but no row; writing would land
                            // before the buffer's first row.
                            if (expert_local < 0 or dst_row < 0)
                                continue;
                            auto shifted_scatter_x = scatter_x + static_cast<int64_t>(dst_row) * hidden_int4;
                            if (scatter_use_reg) {
                        #pragma unroll
                                for (int r = 0; r < kScatterRegInt4; ++r) {
                                    const int i4 = lane_id + r * kGroupSize;
                                    if (i4 < hidden_int4)
                                        st_na_global(shifted_scatter_x + i4, scatter_row_reg[r]);
                                }
                            } else {
                                if constexpr (kSuperNode) {
                                    // EP40 runs 16-lane groups, so the 32-lane emulated copy
                                    // would leave half of every stride uncovered.
                                    if constexpr (kNumRanks == 40) {
                                        for (int i4 = lane_id; i4 < hidden_int4; i4 += kGroupSize)
                                            st_na_global(shifted_scatter_x + i4,
                                                         ld_nc_global(shifted_buffer_x_int4 + i4));
                                    } else {
                                        UNROLLED_WARP_COPY_EMULATED(2, lane_id, hidden_int4, shifted_scatter_x,
                                                                   shifted_buffer_x_int4, ld_nc_global, st_na_global);
                                    }
                                } else {
                                    UNROLLED_WARP_COPY(2, lane_id, hidden_int4, shifted_scatter_x,
                                                       shifted_buffer_x_int4, ld_nc_global, st_na_global);
                                }
                            }
                            if (scatter_sc_reg_ok) {
                        #pragma unroll
                                for (int r = 0; r < kScatterRegScales; ++r) {
                                    const int is = lane_id + r * kGroupSize;
                                    if (is < num_scales)
                                        scatter_x_scales[static_cast<int64_t>(dst_row) * num_scales + is] =
                                            scatter_sc_reg[r];
                                }
                            } else {
                                for (int is = lane_id; is < num_scales; is += kGroupSize)
                                    scatter_x_scales[static_cast<int64_t>(dst_row) * num_scales + is] =
                                        ld_nc_global(channel_x_scales_buffers.buffer() +
                                                     token_idx_in_buffer * num_scales + is);
                            }
                            // Optional: mode-2001 never reads m_indices; callers pass null to skip.
                            if (lane_id == 0 and scatter_m_indices != nullptr)
                                scatter_m_indices[dst_row] = expert_local;
                            // One float per expert-major row keeps the weights aligned with
                            // `scatter_x` row for row; padding keeps the host's zero fill.
                            if (lane_id == 0 and scatter_topk_weights != nullptr)
                                scatter_topk_weights[dst_row] = route_weight;
                        }
                    }
                    // Replay path: write all topk destinations using the stored index.
                    if (is_scatter_replay) {
                        for (int k = 0; k < scatter_topk; ++k) {
                            const int dst_row = shfl_sync(my_dst, k, kGroupSize);
                            if (dst_row < 0)
                                continue;
                            // The replayed index was authored against the forward scatter_x; a
                            // smaller buffer here would write past the caller's rows.
                            EP_DEVICE_ASSERT(dst_row < scatter_rows);
                            auto shifted_scatter_x = scatter_x + static_cast<int64_t>(dst_row) * hidden_int4;
                            if (scatter_use_reg) {
                        #pragma unroll
                                for (int r = 0; r < kScatterRegInt4; ++r) {
                                    const int i4 = lane_id + r * kGroupSize;
                                    if (i4 < hidden_int4)
                                        st_na_global(shifted_scatter_x + i4, scatter_row_reg[r]);
                                }
                            } else {
                                if constexpr (kSuperNode) {
                                    // EP40 runs 16-lane groups, so the 32-lane emulated copy
                                    // would leave half of every stride uncovered.
                                    if constexpr (kNumRanks == 40) {
                                        for (int i4 = lane_id; i4 < hidden_int4; i4 += kGroupSize)
                                            st_na_global(shifted_scatter_x + i4,
                                                         ld_nc_global(shifted_buffer_x_int4 + i4));
                                    } else {
                                        UNROLLED_WARP_COPY_EMULATED(2, lane_id, hidden_int4, shifted_scatter_x,
                                                                   shifted_buffer_x_int4, ld_nc_global, st_na_global);
                                    }
                                } else {
                                    UNROLLED_WARP_COPY(2, lane_id, hidden_int4, shifted_scatter_x,
                                                       shifted_buffer_x_int4, ld_nc_global, st_na_global);
                                }
                            }
                            if (scatter_sc_reg_ok) {
                        #pragma unroll
                                for (int r = 0; r < kScatterRegScales; ++r) {
                                    const int is = lane_id + r * kGroupSize;
                                    if (is < num_scales)
                                        scatter_x_scales[static_cast<int64_t>(dst_row) * num_scales + is] =
                                            scatter_sc_reg[r];
                                }
                            } else {
                                for (int is = lane_id; is < num_scales; is += kGroupSize)
                                    scatter_x_scales[static_cast<int64_t>(dst_row) * num_scales + is] =
                                        ld_nc_global(channel_x_scales_buffers.buffer() +
                                                     token_idx_in_buffer * num_scales + is);
                            }
                        }
                    }
                }
            }

// Copy `src_idx`
#pragma unroll 4
            for (int chunk_idx = cached_channel_head_idx + recv_thread_id_in_rank;
                 chunk_idx < cached_channel_tail_idx;
                 chunk_idx += kGroupSize * num_recv_warps_per_rank)
                recv_src_idx[total_offset + chunk_idx - cached_channel_head_idx] = ld_nc_global(
                    channel_src_idx_buffers.buffer() + chunk_idx % num_recv_buffer_tokens);

// Copy `topk_idx` and `topk_weights`
// With drop_on_overflow the weight copy reads `scatter_output_index`, which the scatter loop
// above wrote, so fence the two loops the same way this block already fences its warps.
            if (scatter_limits != nullptr)
                peer_barrier.template arrive_and_wait<kGroupSize>(responsible_rank,
                                                                  num_recv_warps_per_rank);
#pragma unroll 4
            for (int idx = recv_thread_id_in_rank; idx < num_recv_tokens * num_topk;
                 idx += kGroupSize * num_recv_warps_per_rank) {
                int chunk_idx = idx / num_topk, token_topk_idx = idx % num_topk;
                int token_idx_in_buffer =
                    (cached_channel_head_idx + chunk_idx) % num_recv_buffer_tokens;
                auto recv_idx =
                    static_cast<int64_t>(total_offset + chunk_idx) * num_topk + token_topk_idx;
                auto buffer_idx = token_idx_in_buffer * num_topk + token_topk_idx;
                auto idx_value = ld_nc_global(channel_topk_idx_buffers.buffer() + buffer_idx);
                auto weight    = ld_nc_global(channel_topk_weights_buffers.buffer() + buffer_idx);
                // With drop_on_overflow a route that found no room is marked unselected: -1 skips
                // it in the grouped GEMM and in ep_gather, and the zero weight keeps its output
                // (and therefore both its gradients) at zero. Remaining weights are not renormalised.
                if (scatter_limits != nullptr and
                    scatter_output_index[static_cast<int64_t>(total_offset + chunk_idx) * num_topk +
                                         token_topk_idx] < 0) {
                    idx_value = -1;
                    weight    = 0.0f;
                }
                recv_topk_idx[recv_idx]     = idx_value;
                recv_topk_weights[recv_idx] = weight;
            }

// Copy `x_scales`
#pragma unroll 4
            for (int i = recv_thread_id_in_rank; i < num_recv_tokens * num_scales;
                 i += kGroupSize * num_recv_warps_per_rank) {
                int chunk_idx = i / num_scales, scales_idx = i % num_scales;
                int token_idx_in_buffer =
                    (cached_channel_head_idx + chunk_idx) % num_recv_buffer_tokens;
                recv_x_scales[static_cast<int64_t>(total_offset + chunk_idx) * num_scales +
                              scales_idx] =
                    ld_nc_global(channel_x_scales_buffers.buffer() +
                                 token_idx_in_buffer * num_scales + scales_idx);
            }

            // Move queue
            cached_channel_head_idx += num_recv_tokens;
            total_offset += num_recv_tokens;
            peer_barrier.template arrive_and_wait<kGroupSize>(responsible_rank,
                                                              num_recv_warps_per_rank);
            if (recv_warp_id_in_rank == num_recv_warps_per_rank - 1 and lane_id == 0)
                st_relaxed_sys_global(channel_head_idx.buffer(), cached_channel_head_idx);

            // Exit
            num_tokens_to_recv -= num_recv_tokens;
        }
    }

    // Clean unused `recv_topk_idx` as -1
    if (num_worst_tokens > 0) {
        auto       rank_prefix_matrix = static_cast<int *>(buffer_ptrs[rank]);
        const auto num_recv_tokens    = rank_prefix_matrix[(kNumRanks - 1) * kNumRanks + rank];
        const auto clean_start        = num_recv_tokens * num_topk + sm_id * kNumThreads;
        const auto clean_end          = num_worst_tokens * num_topk;
        const auto clean_stride       = num_sms * kNumThreads;
#pragma unroll
        for (int i = clean_start + thread_id; i < clean_end; i += clean_stride)
            recv_topk_idx[i] = -1;
    }
}

void dispatch(void *recv_x, float *recv_x_scales, int *recv_src_idx, int64_t *recv_topk_idx,
              float *recv_topk_weights, int *recv_channel_offset, int *send_head, const void *x,
              const float *x_scales, const int64_t *topk_idx, const float *topk_weights,
              const bool *is_token_in_rank, const int *channel_prefix_matrix, int num_tokens,
              int num_worst_tokens, int hidden_int4, int num_topk, int num_experts, int num_scales,
              int scale_token_stride, int scale_hidden_stride, void **buffer_ptrs, int rank,
              int num_ranks, hipStream_t stream, int num_sms, int num_max_send_tokens,
              int num_recv_buffer_tokens, void *scatter_x, int scatter_rows,
              float *scatter_x_scales, float *scatter_topk_weights, int *scatter_output_index,
              int *scatter_m_indices, int *scatter_counters, int *scatter_limits,
              int scatter_topk) {
    constexpr int kNumThreads = 1024;

    // Make sure never OOB
    EP_HOST_ASSERT(static_cast<int64_t>(num_scales) * scale_hidden_stride <
                       std::numeric_limits<int>::max());

#define DISPATCH_LAUNCH_CASE(ranks)                                                                \
    {                                                                                              \
        LAUNCH_KERNEL_NON_COOPERATIVE(                                                             \
            &cfg, dispatch<ranks, kNumThreads, false>, reinterpret_cast<int4 *>(recv_x),          \
            recv_x_scales,                                                                         \
            recv_src_idx, recv_topk_idx, recv_topk_weights, recv_channel_offset, send_head,        \
            reinterpret_cast<const int4 *>(x), x_scales, topk_idx, topk_weights, is_token_in_rank, \
            channel_prefix_matrix, num_tokens, num_worst_tokens, hidden_int4, num_topk,            \
            num_experts, num_scales, scale_token_stride, scale_hidden_stride, buffer_ptrs, rank,   \
            num_max_send_tokens, num_recv_buffer_tokens,                                           \
            reinterpret_cast<int4 *>(scatter_x), scatter_rows, scatter_x_scales,                      \
            scatter_topk_weights, scatter_output_index, scatter_m_indices, scatter_counters,        \
            scatter_limits, scatter_topk);                                                          \
    }                                                                                              \
    break

    // Even-numbered blocks for sending, odd-numbered blocks for receiving.
    EP_HOST_ASSERT(num_sms % 2 == 0);
    SETUP_LAUNCH_CONFIG(num_sms, kNumThreads, stream);
    SWITCH_FULL_WARP_RANKS(DISPATCH_LAUNCH_CASE);
#undef DISPATCH_LAUNCH_CASE
}

void dispatch_super_node(void *recv_x, float *recv_x_scales, int *recv_src_idx,
                         int64_t *recv_topk_idx, float *recv_topk_weights,
                         int *recv_channel_offset, int *send_head, const void *x,
                         const float *x_scales, const int64_t *topk_idx,
                         const float *topk_weights, const bool *is_token_in_rank,
                         const int *channel_prefix_matrix, int num_tokens,
                         int num_worst_tokens, int hidden_int4, int num_topk,
                         int num_experts, int num_scales, int scale_token_stride,
                         int scale_hidden_stride, void **buffer_ptrs, int rank,
                         int num_ranks, hipStream_t stream, int num_sms,
                         int num_max_send_tokens, int num_recv_buffer_tokens, void *scatter_x,
                         int scatter_rows, float *scatter_x_scales, float *scatter_topk_weights,
                         int *scatter_output_index, int *scatter_m_indices, int *scatter_counters,
                         int *scatter_limits, int scatter_topk) {
    const int num_threads = num_ranks == 40 ? 640 : 1024;

    EP_HOST_ASSERT(static_cast<int64_t>(num_scales) * scale_hidden_stride <
                       std::numeric_limits<int>::max());
    EP_HOST_ASSERT(num_ranks <= NUM_MAX_MNNVL_PEERS);

#define DISPATCH_SUPER_NODE_LAUNCH_CASE(ranks)                                                     \
    {                                                                                              \
        LAUNCH_KERNEL_NON_COOPERATIVE(                                                             \
            &cfg, dispatch<ranks, (ranks == 40 ? 640 : 1024), true>,                           \
            reinterpret_cast<int4 *>(recv_x),                                                  \
            recv_x_scales, recv_src_idx, recv_topk_idx, recv_topk_weights, recv_channel_offset,    \
            send_head, reinterpret_cast<const int4 *>(x), x_scales, topk_idx, topk_weights,       \
            is_token_in_rank, channel_prefix_matrix, num_tokens, num_worst_tokens, hidden_int4,   \
            num_topk, num_experts, num_scales, scale_token_stride, scale_hidden_stride,           \
            buffer_ptrs, rank, num_max_send_tokens, num_recv_buffer_tokens,                      \
            reinterpret_cast<int4 *>(scatter_x), scatter_rows, scatter_x_scales,                  \
            scatter_topk_weights, scatter_output_index, scatter_m_indices, scatter_counters,      \
            scatter_limits, scatter_topk);                                                         \
    }                                                                                              \
    break

    EP_HOST_ASSERT(num_sms % 2 == 0);
    SETUP_LAUNCH_CONFIG(num_sms, num_threads, stream);
    SWITCH_RANKS(DISPATCH_SUPER_NODE_LAUNCH_CASE);
#undef DISPATCH_SUPER_NODE_LAUNCH_CASE
}
template <int kNumRanks, bool kSuperNode>
__global__ void __launch_bounds__(kSuperNode ? 1024
                                             : kWarpSize * 16,
                                  1)
    cached_notify_combine_kernel(void **buffer_ptrs, int *send_head, int num_channels,
                                 int num_recv_tokens, int num_memset_int,
                                 int **barrier_signal_ptrs, int rank) {
    constexpr int kGroupSize = kSuperNode ? (kNumRanks == 40 ? 16 : kEmulatedWarpSize) : kWarpSize;
    const auto sm_id = static_cast<int>(blockIdx.x);
    if (sm_id == 0) {
        // Barrier before cleaning
        barrier_block<kNumRanks, true>(barrier_signal_ptrs, rank);

        // Clean
        auto thread_id = static_cast<int>(threadIdx.x), num_threads = static_cast<int>(blockDim.x);
        auto ptr = static_cast<int *>(buffer_ptrs[rank]);
#pragma unroll
        for (int i = thread_id; i < num_memset_int; i += num_threads)
            ptr[i] = 0;

        // Barrier after cleaning
        barrier_block<kNumRanks>(barrier_signal_ptrs, rank);
    } else {
        const auto channel_id = sm_id - 1;
        const auto thread_id  = static_cast<int>(threadIdx.x);
        const auto rank_id    = thread_id / kGroupSize;
        const auto lane_id    = thread_id % kGroupSize;
        if (rank_id >= kNumRanks)
            return;

        int token_start_idx, token_end_idx;
        get_channel_task_range(num_recv_tokens, num_channels, channel_id, token_start_idx,
                               token_end_idx);

        // NOTES: `1 << 25` is a heuristic large number
        int last_head = 1 << 25;
#pragma unroll
        for (int token_idx_tail = token_end_idx - 1; token_idx_tail >= token_start_idx;
             token_idx_tail -= kGroupSize) {
            int  token_idx = token_idx_tail - lane_id, expected_head = 0;
            auto current_head = (token_idx >= token_start_idx)
                                    ? __ldg(send_head + token_idx * kNumRanks + rank_id)
                                    : -1;
            for (int i = 0; i < min(kGroupSize, token_idx_tail - token_start_idx + 1); ++i) {
                const int head = shfl_sync(current_head, i, kGroupSize);
                if (head < 0) {
                    if (lane_id == i)
                        expected_head = -last_head - 1;
                } else {
                    last_head = head;
                }
            }
            if (current_head < 0 and token_idx >= token_start_idx)
                send_head[token_idx * kNumRanks + rank_id] = expected_head;
        }
    }
}

void cached_notify_combine(void **buffer_ptrs, int *send_head, int num_channels,
                           int num_recv_tokens, int num_memset_int, int **barrier_signal_ptrs,
                           int rank, int num_ranks, hipStream_t stream) {
#define CACHED_NOTIFY_COMBINE(ranks)                                                               \
    LAUNCH_KERNEL_NON_COOPERATIVE(&cfg, cached_notify_combine_kernel<ranks, false>, buffer_ptrs,   \
                                  send_head,                                                       \
                                  num_channels, num_recv_tokens, num_memset_int,                   \
                                  barrier_signal_ptrs, rank);                                      \
    break

    const int num_threads = ::max(128, kWarpSize * num_ranks);
    EP_HOST_ASSERT(num_ranks <= num_threads);
    EP_HOST_ASSERT(num_threads <= 1024);
    EP_HOST_ASSERT(1 + num_channels <= num_channels * 2);
    SETUP_LAUNCH_CONFIG(1 + num_channels, num_threads, stream);
    SWITCH_FULL_WARP_RANKS(CACHED_NOTIFY_COMBINE);
#undef CACHED_NOTIFY_COMBINE
}

void cached_notify_combine_super_node(void **buffer_ptrs, int *send_head, int num_channels,
                                      int num_recv_tokens, int num_memset_int,
                                      int **barrier_signal_ptrs, int rank, int num_ranks,
                                      hipStream_t stream) {
#define CACHED_NOTIFY_COMBINE_SUPER_NODE(ranks)                                                    \
    LAUNCH_KERNEL_NON_COOPERATIVE(&cfg, cached_notify_combine_kernel<ranks, true>, buffer_ptrs,    \
                                  send_head, num_channels, num_recv_tokens, num_memset_int,        \
                                  barrier_signal_ptrs, rank);                                      \
    break

    const int num_threads = ::max(128, (num_ranks == 40 ? 16 : kEmulatedWarpSize) * num_ranks);
    EP_HOST_ASSERT(num_ranks <= NUM_MAX_MNNVL_PEERS);
    EP_HOST_ASSERT(num_threads <= 1024);
    EP_HOST_ASSERT(1 + num_channels <= num_channels * 2);
    SETUP_LAUNCH_CONFIG(1 + num_channels, num_threads, stream);
    SWITCH_RANKS(CACHED_NOTIFY_COMBINE_SUPER_NODE);
#undef CACHED_NOTIFY_COMBINE_SUPER_NODE
}

// fp32, k ascending, one final cast: numerically equivalent to a standalone ep_gather, but
// each contributing rank's partial sum takes one extra bf16 round-trip through its slot.
template <typename dtype_t, int kConcK, int kTileInt4>
__forceinline__ __device__ void
fused_gather_store(int4 *dst, const int4 *x_int4, int hidden_int4, int gather_topk,
                   int gk_row, float gk_w, int lane_id) {
    constexpr int kDtypePerInt4 = sizeof(int4) / sizeof(dtype_t);
    for (int c0 = 0; c0 < hidden_int4; c0 += kTileInt4 * kWarpSize) {
        float acc[kTileInt4][kDtypePerInt4] = {};
        for (int k0 = 0; k0 < gather_topk; k0 += kConcK) {
            int4  stage[kConcK][kTileInt4];
            int   rows[kConcK];
            float ws[kConcK];
#pragma unroll
            for (int u = 0; u < kConcK; ++u) {
                const int k = k0 + u;
                rows[u]     = (k < gather_topk) ? shfl_sync(gk_row, k) : -1;
                ws[u]       = (k < gather_topk) ? shfl_sync(gk_w, k) : 0.0f;
            }
#pragma unroll
            for (int u = 0; u < kConcK; ++u) {
                // Skipping the load beats clamping the row and loading anyway (measured 2.1x slower).
                if (rows[u] < 0)
                    continue;
                auto src_ptr = x_int4 + static_cast<int64_t>(rows[u]) * hidden_int4;
#pragma unroll
                for (int v = 0; v < kTileInt4; ++v) {
                    const int c = c0 + v * kWarpSize + lane_id;
                    if (c < hidden_int4)
                        stage[u][v] = ld_nc_global(src_ptr + c);
                }
            }
#pragma unroll
            for (int u = 0; u < kConcK; ++u) {
                if (rows[u] < 0)
                    continue;
#pragma unroll
                for (int v = 0; v < kTileInt4; ++v) {
                    if (c0 + v * kWarpSize + lane_id >= hidden_int4)
                        continue;
                    auto sv = reinterpret_cast<const dtype_t *>(stage[u] + v);
#pragma unroll
                    for (int j = 0; j < kDtypePerInt4; ++j)
                        acc[v][j] += static_cast<float>(sv[j]) * ws[u];
                }
            }
        }
#pragma unroll
        for (int v = 0; v < kTileInt4; ++v) {
            const int c = c0 + v * kWarpSize + lane_id;
            if (c >= hidden_int4)
                continue;
            int4 out_int4;
            auto ov = reinterpret_cast<dtype_t *>(&out_int4);
#pragma unroll
            for (int j = 0; j < kDtypePerInt4; ++j)
                ov[j] = static_cast<dtype_t>(acc[v][j]);
            st_na_global(dst + c, out_int4);
        }
    }
}

template <typename dtype_t, int kNumRanks, int kNumThreads, bool kSuperNode>
__global__ void __launch_bounds__(kNumThreads, 1)
    combine(dtype_t *recv_x, float *recv_topk_weights, const dtype_t *x, const float *topk_weights,
            const dtype_t *bias_0, const dtype_t *bias_1, const int *src_idx,
            const int *rank_prefix_matrix, const int *channel_prefix_matrix, int *send_head,
            int num_tokens, int num_recv_tokens, int hidden, int num_topk, void **buffer_ptrs,
            int rank, int num_max_send_tokens, int num_recv_buffer_tokens) {
    const auto num_sms   = static_cast<int>(gridDim.x);
    const auto thread_id = static_cast<int>(threadIdx.x);
    constexpr int kSendWarpSize = kSuperNode ? (kNumRanks == 40 ? 16 : kEmulatedWarpSize) : kWarpSize;
    EP_STATIC_ASSERT(kNumThreads % kNumRanks == 0 and (kNumThreads / kNumRanks) % kSendWarpSize == 0,
                     "A rank's threads must be whole subgroups");
    const auto sm_id = static_cast<int>(blockIdx.x);
    auto lane_id = thread_id % kSendWarpSize;
    const auto num_channels        = num_sms / 2;
    const bool is_sender           = sm_id % 2 == 0;
    const int  responsible_channel = sm_id / 2;
    EP_DEVICE_ASSERT(num_topk <= kSendWarpSize);

    constexpr int kDtypePerInt4 = sizeof(int4) / sizeof(dtype_t);
    int           hidden_int4   = hidden * sizeof(dtype_t) / sizeof(int4);
    auto          x_int4        = reinterpret_cast<const int4 *>(x);
    auto          bias_0_int4   = reinterpret_cast<const int4 *>(bias_0);
    auto          bias_1_int4   = reinterpret_cast<const int4 *>(bias_1);
    auto          recv_int4     = reinterpret_cast<int4 *>(recv_x);

    __shared__ PeerGroupBarrier<kNumRanks> peer_barrier;
    peer_barrier.init(thread_id);
    __syncthreads();

    if (is_sender) {
        // Workers for sending
        // Several warps are responsible for a single rank
        constexpr int num_send_warps_per_rank = (kNumThreads / kSendWarpSize) / kNumRanks;
        constexpr int num_send_warps          = num_send_warps_per_rank * kNumRanks;
        const auto    send_thread_id          = thread_id;
        const auto    send_warp_id            = send_thread_id / kSendWarpSize;
        const auto    send_rank_id            = (responsible_channel + send_warp_id) % kNumRanks;
        const auto    send_warp_id_in_rank    = send_warp_id / kNumRanks;
        EP_STATIC_ASSERT(num_send_warps * kSendWarpSize == kNumThreads, "Invalid warp count");

        // Calculate pointers by the specific layout
        auto ptr = reinterpret_cast<void *>(static_cast<int8_t *>(buffer_ptrs[send_rank_id]));
        auto num_channels_total  = num_channels * kNumRanks;
        auto channel_rank_offset = responsible_channel * kNumRanks + rank;

        // Channel meta data
        // `head_idx`: kNumChannels * kNumRanks * sizeof(int)
        // `tail_idx`: kNumChannels * kNumRanks * sizeof(int)
        // `x_buffers`: kNumChannels * kNumRanks * num_recv_buffer_tokens * hidden_int4 *
        // sizeof(int4) `src_idx_buffers`: kNumChannels * kNumRanks * num_recv_buffer_tokens *
        // sizeof(int) `topk_weights_buffers`: kNumChannels * kNumRanks * num_recv_buffer_tokens *
        // num_topk * sizeof(float)

        auto channel_head_idx = Buffer<int>(ptr, num_channels_total, channel_rank_offset);
        auto channel_tail_idx = Buffer<int>(ptr, num_channels_total, channel_rank_offset);
        // 64-bit element counts/offsets to mirror the dispatch layout (EP32 x-region ~3.5GB).
        const int64_t num_recv_buffer_tokens64 = num_recv_buffer_tokens;
        auto channel_x_buffers =
            Buffer<int4>(ptr, num_channels_total * num_recv_buffer_tokens64 * hidden_int4,
                         channel_rank_offset * num_recv_buffer_tokens64 * hidden_int4);
        auto channel_src_idx_buffers = Buffer<int>(ptr, num_channels_total * num_recv_buffer_tokens64,
                                                   channel_rank_offset * num_recv_buffer_tokens64);
        auto channel_topk_weights_buffers =
            Buffer<float>(ptr, num_channels_total * num_recv_buffer_tokens64 * num_topk,
                          channel_rank_offset * num_recv_buffer_tokens64 * num_topk);

        // Get tasks
        // NOTES: `channel_offset` is already shifted
        int rank_offset =
            send_rank_id > 0 ? rank_prefix_matrix[(send_rank_id - 1) * kNumRanks + rank] : 0;
        int num_rank_tokens = rank_prefix_matrix[send_rank_id * kNumRanks + rank] - rank_offset;
        int channel_offset =
            channel_prefix_matrix[send_rank_id * num_channels + responsible_channel];
        int num_channel_tokens =
            (responsible_channel == num_channels - 1
                 ? num_rank_tokens
                 : channel_prefix_matrix[send_rank_id * num_channels + responsible_channel + 1]) -
            channel_offset;
        int token_start_idx = rank_offset + channel_offset,
            token_end_idx   = rank_offset + channel_offset + num_channel_tokens;

        // Iterate over all tokens and send by chunks
        int current_channel_tail_idx = 0;
        for (int64_t token_idx = token_start_idx; token_idx < token_end_idx;) {
            // Check destination queue emptiness, or wait a buffer to be released (rare cases)
            auto start_time = wall_clock64();
            int  num_round_tokens =
                min(num_max_send_tokens, token_end_idx - static_cast<int>(token_idx));
            while (lane_id == 0) {
                // NOTES: we only consider the worst case, because counting the real numbers are
                // time-consuming
                int num_used_slots =
                    current_channel_tail_idx - ld_volatile_global(channel_head_idx.buffer());
                if (num_recv_buffer_tokens - num_used_slots >= num_round_tokens)
                    break;

                // Rare cases to loop again
                if (wall_clock64() - start_time > NUM_TIMEOUT_CYCLES) {
                    printf(
                        "DeepEP timeout for combine senders, rank %d, responsible_channel = %d\n",
                        rank, responsible_channel);
                    trap();
                }
            }
            syncwarp();

// Send by chunk
#pragma unroll
            for (int i = send_warp_id_in_rank; i < num_round_tokens; i += num_send_warps_per_rank) {
                // Get an empty slot
                int dst_slot_idx = (current_channel_tail_idx + i) % num_recv_buffer_tokens;

                // Copy data
                auto shifted_x_buffers = channel_x_buffers.buffer() + dst_slot_idx * hidden_int4;
                auto shifted_x         = x_int4 + (token_idx + i) * hidden_int4;
                if constexpr (kSuperNode) {
                    if constexpr (kNumRanks == 40) {
                        for (int c = lane_id; c < hidden_int4; c += kSendWarpSize)
                            st_na_global(shifted_x_buffers + c, ld_nc_global(shifted_x + c));
                    } else {
                        UNROLLED_WARP_COPY_EMULATED(2, lane_id, hidden_int4, shifted_x_buffers,
                                                   shifted_x, ld_nc_global, st_na_global);
                    }
                } else {
                    UNROLLED_WARP_COPY(2, lane_id, hidden_int4, shifted_x_buffers, shifted_x,
                                       ld_nc_global, st_na_global);
                }

                // Send source index
                if (lane_id == 0)
                    channel_src_idx_buffers[dst_slot_idx] = __ldg(src_idx + token_idx + i);

                // Send `topk_weights`
                if (num_topk > 0 and lane_id < num_topk)
                    channel_topk_weights_buffers[dst_slot_idx * num_topk + lane_id] =
                        __ldg(topk_weights + (token_idx + i) * num_topk + lane_id);
            }
            token_idx += num_round_tokens;
            current_channel_tail_idx += num_round_tokens;

            // Move tail index
            peer_barrier.template arrive_and_wait<kSendWarpSize>(send_rank_id,
                                                                 num_send_warps_per_rank);
            if (lane_id == 0 and send_warp_id_in_rank == 0)
                st_relaxed_sys_global(channel_tail_idx.buffer(), current_channel_tail_idx);
        }
    } else {
        // Workers for receiving
        // One warp for moving the queue head, others for reduction
        if constexpr (kSuperNode)
            lane_id = get_lane_id();
        constexpr int num_recv_warps = kNumThreads / kWarpSize;
        const auto    recv_warp_id   = thread_id / kWarpSize;
        EP_DEVICE_ASSERT(kNumRanks <= kWarpSize and kNumThreads > kWarpSize);
        EP_DEVICE_ASSERT(thread_id >= 0 and kNumThreads % kWarpSize == 0);

        // Shared head, tail and retired flags for receiver warps
        __shared__ volatile int  warp_channel_head_idx[num_recv_warps][kNumRanks];
        __shared__ volatile int  channel_tail_idx[kNumRanks];
        __shared__ volatile bool warp_retired[num_recv_warps];
        if (thread_id < num_recv_warps)
            warp_retired[thread_id] = false;
        if (lane_id < kNumRanks)
            warp_channel_head_idx[recv_warp_id][lane_id] = 0;
        if (thread_id < kNumRanks)
            channel_tail_idx[thread_id] = 0;

        __syncthreads();

        if (thread_id < kWarpSize) {
            int *channel_head_idx_ptr =
                static_cast<int *>(buffer_ptrs[rank]) + responsible_channel * kNumRanks + lane_id;
            int *channel_tail_idx_ptr = channel_head_idx_ptr + num_channels * kNumRanks;

            // Queue head updater
            int last_head = 0;
            while (lane_id < kNumRanks) {
                // Check retired
                bool retired = true;
#pragma unroll
                for (int i = 1; i < num_recv_warps; ++i)
                    retired = retired and warp_retired[i];
                if (retired)
                    break;

                // Update queue tail
                channel_tail_idx[lane_id] = ld_relaxed_sys_global(channel_tail_idx_ptr);

                // Update minimum head
                int min_head = std::numeric_limits<int>::max();
#pragma unroll
                for (int i = 1; i < num_recv_warps; ++i)
                    if (not warp_retired[i])
                        min_head = min(min_head, warp_channel_head_idx[i][lane_id]);
                if (min_head != std::numeric_limits<int>::max() and min_head > last_head)
                    st_relaxed_sys_global(channel_head_idx_ptr, last_head = min_head);
            }
        } else {
            // Receivers
            // Channel metadata
            // All lanes will use data buffer, but only rank lane will use `head/tail/src_idx`
            Buffer<int4>  channel_x_buffers[kNumRanks];
            Buffer<float> channel_topk_weights_buffers[kNumRanks];

// Calculate pointers by the specific layout
#pragma unroll
            for (int i = 0; i < kNumRanks; ++i) {
                auto channel_rank_offset = responsible_channel * kNumRanks + i;
                auto num_channels_total  = num_channels * kNumRanks;
                // 64-bit element counts/offsets to mirror the dispatch layout (EP32 x-region ~3.5GB).
                const int64_t num_recv_buffer_tokens64 = num_recv_buffer_tokens;
                // `head_idx` & `tail_idx`: kNumChannels * kNumRanks * sizeof(int)
                auto ptr = reinterpret_cast<void *>(static_cast<int8_t *>(buffer_ptrs[rank]) +
                                                    2 * num_channels * kNumRanks * sizeof(int));

                // `x_buffers`: kNumChannels * kNumRanks * num_recv_buffer_tokens * hidden_int4 *
                // sizeof(int4)
                channel_x_buffers[i] =
                    Buffer<int4>(ptr, num_channels_total * num_recv_buffer_tokens64 * hidden_int4,
                                 channel_rank_offset * num_recv_buffer_tokens64 * hidden_int4);

                // `src_idx_buffers`: kNumChannels * kNumRanks * num_recv_buffer_tokens *
                // sizeof(int)
                ptr = reinterpret_cast<void *>(static_cast<int8_t *>(ptr) +
                                               num_channels_total * num_recv_buffer_tokens64 *
                                                   sizeof(int));

                // `topk_weights_buffers`: kNumChannels * kNumRanks * num_recv_buffer_tokens *
                // num_topk * sizeof(float)
                channel_topk_weights_buffers[i] =
                    Buffer<float>(ptr, num_channels_total * num_recv_buffer_tokens64 * num_topk,
                                  channel_rank_offset * num_recv_buffer_tokens64 * num_topk);
            }

            // The same tokens as the dispatch process
            int token_start_idx, token_end_idx;
            get_channel_task_range(num_recv_tokens, num_channels, responsible_channel,
                                   token_start_idx, token_end_idx);

            // Iterate over all tokens and combine
            for (int64_t token_idx = token_start_idx + recv_warp_id - 1; token_idx < token_end_idx;
                 token_idx += num_recv_warps - 1) {
                // Read expected head
                int expected_head = -1;
                if (lane_id < kNumRanks)
                    expected_head = ld_nc_global(send_head + token_idx * kNumRanks + lane_id);

                auto start_time = wall_clock64();
                while (__any(channel_tail_idx[lane_id] <= expected_head and expected_head >= 0)) {
                    // Timeout check
                    if (wall_clock64() - start_time > NUM_TIMEOUT_CYCLES) {
                        printf("DeepEP timeout for combine receivers, rank %d, responsible_channel "
                               "= %d, expect = %d\n",
                               rank, responsible_channel, expected_head);
                        trap();
                    }
                }
                syncwarp();

                // Broadcast current heads
                int num_topk_ranks = 0, topk_ranks[kNumRanks], slot_indices[kNumRanks];
#pragma unroll
                for (int i = 0; i < kNumRanks; ++i) {
                    auto expected_head_i = __shfl(expected_head, i);
                    if (expected_head_i >= 0) {
                        slot_indices[num_topk_ranks] = expected_head_i % num_recv_buffer_tokens;
                        topk_ranks[num_topk_ranks++] = i;
                    }
                }

// Reduce data
#pragma unroll
                for (int i = lane_id; i < hidden_int4; i += kWarpSize) {
                    // Read bias
                    // TODO: make it as a template
                    int4  bias_0_value_int4     = bias_0_int4 != nullptr
                                                      ? __ldg(bias_0_int4 + token_idx * hidden_int4 + i)
                                                      : make_int4(0, 0, 0, 0);
                    int4  bias_1_value_int4     = bias_1_int4 != nullptr
                                                      ? __ldg(bias_1_int4 + token_idx * hidden_int4 + i)
                                                      : make_int4(0, 0, 0, 0);
                    float values[kDtypePerInt4] = {0};
                    auto  bias_0_values = reinterpret_cast<const dtype_t *>(&bias_0_value_int4);
                    auto  bias_1_values = reinterpret_cast<const dtype_t *>(&bias_1_value_int4);
#pragma unroll
                    for (int j = 0; j < kDtypePerInt4; ++j)
                        values[j] = static_cast<float>(bias_0_values[j]) +
                                    static_cast<float>(bias_1_values[j]);
#pragma unroll
                    for (int j = 0; j < num_topk_ranks; ++j) {
                        int4 recv_value = __ldg(channel_x_buffers[topk_ranks[j]].buffer() +
                                                slot_indices[j] * hidden_int4 + i);
                        const dtype_t *recv_dtypes = reinterpret_cast<const dtype_t *>(&recv_value);

#pragma unroll
                        for (int k = 0; k < kDtypePerInt4; ++k)
                            values[k] += static_cast<float>(recv_dtypes[k]);
                    }

                    // Cast back to `dtype_t`
                    int4 out_int4;
                    auto out_dtypes = reinterpret_cast<dtype_t *>(&out_int4);
#pragma unroll
                    for (int j = 0; j < kDtypePerInt4; ++j)
                        out_dtypes[j] = static_cast<dtype_t>(values[j]);

                    recv_int4[token_idx * hidden_int4 + i] = out_int4;
                }

                // Reduce `topk_weights`
                if (lane_id < num_topk) {
                    float value = 0;
#pragma unroll
                    for (int i = 0; i < num_topk_ranks; ++i)
                        value += ld_nc_global(channel_topk_weights_buffers[topk_ranks[i]].buffer() +
                                              slot_indices[i] * num_topk + lane_id);
                    recv_topk_weights[token_idx * num_topk + lane_id] = value;
                }
                // Update head
                if (lane_id < kNumRanks)
                    warp_channel_head_idx[recv_warp_id][lane_id] =
                        (expected_head < 0) ? -expected_head - 1 : expected_head + 1;
            }

            // Retired
            syncwarp();
            if (lane_id == 0)
                warp_retired[recv_warp_id] = true;
        }
    }
}

// Three launches replace the credit-ring sender/receiver pair: send gathers straight into
// the peer, then a barrier, then reduce sums the per-source-rank slots.

// Same body as intranode::barrier, but that one launches cooperatively (GWS queue); this runs
// once per combine, so it takes the plain launch.
template <int kNumRanks>
__global__ void combine_gather_barrier(int **barrier_signal_ptrs, int rank) {
    barrier_block<kNumRanks>(barrier_signal_ptrs, rank);
}

template <typename dtype_t, int kNumRanks, int kNumThreads, int kConcK, int kTileInt4>
__global__ void __launch_bounds__(kNumThreads, 1)
combine_gather_send(const dtype_t *x, int x_rows, const int *src_idx,
                 const int *rank_prefix_matrix, int num_slots, int hidden, int gather_topk,
                 void **buffer_ptrs, int rank, const int *gather_index,
                 const int64_t *gather_topk_ids, const float *gather_weights,
                 const float *topk_weights, int num_topk) {
    const int hidden_int4 = hidden * sizeof(dtype_t) / sizeof(int4);
    auto      x_int4      = reinterpret_cast<const int4 *>(x);

    constexpr int num_warps   = kNumThreads / kWarpSize;
    const auto    warp_id     = static_cast<int>(threadIdx.x) / kWarpSize;
    const auto    lane_id     = get_lane_id();
    const int     global_warp = static_cast<int>(blockIdx.x) * num_warps + warp_id;
    const int     total_warps = static_cast<int>(gridDim.x) * num_warps;

    // Partition warps by destination: the recv order is rank-major, so a plain grid-stride
    // drives only 2-3 of the 7 peer links (52 vs 93 GB/s).
    const int dst_rank      = global_warp % kNumRanks;
    const int warps_per_dst = total_warps / kNumRanks;
    const int warp_in_dst   = global_warp / kNumRanks;
    const int t_lo          = dst_rank == 0
                                  ? 0
                                  : __ldg(rank_prefix_matrix + (dst_rank - 1) * kNumRanks + rank);
    const int t_hi          = __ldg(rank_prefix_matrix + dst_rank * kNumRanks + rank);

    for (int t = t_lo + warp_in_dst; t < t_hi; t += warps_per_dst) {
        const int  slot = __ldg(src_idx + t);
        // `slot` indexes the destination's token count, which the host cannot check; a peer with
        // more tokens would land past its slot region.
        EP_DEVICE_ASSERT(slot >= 0 and slot < num_slots);
        const auto dst  = reinterpret_cast<int4 *>(buffer_ptrs[dst_rank]) +
                         (static_cast<int64_t>(rank) * num_slots + slot) * hidden_int4;

        const int64_t g_base = static_cast<int64_t>(t) * gather_topk;
        int           gk_row = -1;
        float         gk_w   = 0.0f;
        if (lane_id < gather_topk and __ldg(gather_topk_ids + g_base + lane_id) >= 0) {
            gk_row = __ldg(gather_index + g_base + lane_id);
            gk_w   = __ldg(gather_weights + g_base + lane_id);
            // Upper bound only: a negative row means this k is not ours and the store loop
            // already skips it. Trapping on that would turn a tolerated miss into a crash.
            EP_DEVICE_ASSERT(gk_row < x_rows);
        }
        fused_gather_store<dtype_t, kConcK, kTileInt4>(dst, x_int4, hidden_int4, gather_topk,
                                                      gk_row, gk_w, lane_id);

        // Write topk weight gradients if provided: one value per gathered row, read through
        // the same `gk_row` as the data gather, so the gradient travels in the scatter
        // buffer's own row order instead of a separate (t, k) layout.
        if (topk_weights != nullptr and lane_id < num_topk) {
            const float grad = gk_row >= 0 ? __ldg(topk_weights + gk_row) : 0.0f;
            // Weight region follows all hidden slots: kNumRanks * num_slots * hidden_int4 int4s.
            auto weight_dst = reinterpret_cast<float *>(buffer_ptrs[dst_rank]) +
                              static_cast<int64_t>(kNumRanks) * num_slots * hidden_int4 * (sizeof(int4) / sizeof(float)) +
                              (static_cast<int64_t>(rank) * num_slots + slot) * num_topk + lane_id;
            *weight_dst = grad;
        }
    }
    memory_fence();
}

template <typename dtype_t, int kNumRanks, int kNumThreads>
__global__ void __launch_bounds__(kNumThreads, 1)
combine_gather_reduce(dtype_t *recv_x, const dtype_t *bias_0, const dtype_t *bias_1,
                   const int *send_head, int num_recv_tokens, int num_slots, int hidden,
                   void **buffer_ptrs, int rank, float *recv_topk_weights, int num_topk) {
    constexpr int kDtypePerInt4 = sizeof(int4) / sizeof(dtype_t);
    const int     hidden_int4   = hidden * sizeof(dtype_t) / sizeof(int4);
    auto          recv_int4     = reinterpret_cast<int4 *>(recv_x);
    auto          bias_0_int4   = reinterpret_cast<const int4 *>(bias_0);
    auto          bias_1_int4   = reinterpret_cast<const int4 *>(bias_1);
    auto          base          = reinterpret_cast<const int4 *>(buffer_ptrs[rank]);

    constexpr int num_warps   = kNumThreads / kWarpSize;
    const auto    warp_id     = static_cast<int>(threadIdx.x) / kWarpSize;
    const auto    lane_id     = get_lane_id();
    const int     global_warp = static_cast<int>(blockIdx.x) * num_warps + warp_id;
    const int     total_warps = static_cast<int>(gridDim.x) * num_warps;

    for (int t = global_warp; t < num_recv_tokens; t += total_warps) {
        // Contributing source ranks, ASCENDING -- the existing receiver's order.
        int num_src = 0, srcs[kNumRanks];
#pragma unroll
        for (int r = 0; r < kNumRanks; ++r)
            if (__ldg(send_head + static_cast<int64_t>(t) * kNumRanks + r) >= 0)
                srcs[num_src++] = r;

        for (int i = lane_id; i < hidden_int4; i += kWarpSize) {
            const int64_t off = static_cast<int64_t>(t) * hidden_int4 + i;
            int4          b0  = bias_0_int4 != nullptr ? __ldg(bias_0_int4 + off)
                                                       : make_int4(0, 0, 0, 0);
            int4          b1  = bias_1_int4 != nullptr ? __ldg(bias_1_int4 + off)
                                                       : make_int4(0, 0, 0, 0);
            float         values[kDtypePerInt4];
            auto          b0v = reinterpret_cast<const dtype_t *>(&b0);
            auto          b1v = reinterpret_cast<const dtype_t *>(&b1);
#pragma unroll
            for (int j = 0; j < kDtypePerInt4; ++j)
                values[j] = static_cast<float>(b0v[j]) + static_cast<float>(b1v[j]);
#pragma unroll
            for (int j = 0; j < kNumRanks; ++j) {
                if (j >= num_src)
                    break;
                int4 rv = __ldg(base + (static_cast<int64_t>(srcs[j]) * num_slots + t) *
                                               hidden_int4 + i);
                auto rd = reinterpret_cast<const dtype_t *>(&rv);
#pragma unroll
                for (int k = 0; k < kDtypePerInt4; ++k)
                    values[k] += static_cast<float>(rd[k]);
            }
            int4 out_int4;
            auto ov = reinterpret_cast<dtype_t *>(&out_int4);
#pragma unroll
            for (int j = 0; j < kDtypePerInt4; ++j)
                ov[j] = static_cast<dtype_t>(values[j]);
            recv_int4[off] = out_int4;
        }

        // Reduce topk weight gradients if requested.
        if (recv_topk_weights != nullptr and lane_id < num_topk) {
            float weight_sum = 0.0f;
            auto weight_base = reinterpret_cast<const float *>(buffer_ptrs[rank]) +
                               static_cast<int64_t>(kNumRanks) * num_slots * hidden_int4 * (sizeof(int4) / sizeof(float));
#pragma unroll
            for (int j = 0; j < kNumRanks; ++j) {
                if (j >= num_src)
                    break;
                float grad = __ldg(weight_base + (static_cast<int64_t>(srcs[j]) * num_slots + t) * num_topk + lane_id);
                weight_sum += grad;
            }
            recv_topk_weights[static_cast<int64_t>(t) * num_topk + lane_id] = weight_sum;
        }
    }
}

void combine_gather(hipDataType type, void *recv_x, const void *x, int x_rows, const void *bias_0,
                 const void *bias_1, const int *src_idx, const int *rank_prefix_matrix,
                 const int *send_head, int num_recv_tokens, int num_slots, int hidden,
                 void **buffer_ptrs, int **barrier_signal_ptrs, int rank, int num_ranks,
                 hipStream_t stream, const int *gather_index, const int64_t *gather_topk_ids,
                 const float *gather_weights, int gather_topk, const float *topk_weights,
                 float *recv_topk_weights, int num_topk) {
    constexpr int kNumThreads = 256;
    constexpr int kNumBlocks  = 1024;
    constexpr int kWarpsPerBlock = kNumThreads / kWarpSize;

    // The send kernel partitions warps by `global_warp % kNumRanks`, so uneven division would
    // silently drop each peer's tail; a `config.num_sms` grid could break it. Round the grid down
    // to a multiple of the rank count: every group up to EP32 keeps the full 1024 blocks, and
    // EP40 lands on 1000 x 4 warps = 100 warps per destination.
    EP_HOST_ASSERT(kNumBlocks >= num_ranks);
    const int num_blocks = num_ranks * (kNumBlocks / num_ranks);
    EP_HOST_ASSERT((num_blocks * kWarpsPerBlock) % num_ranks == 0);

#define COMBINE_GATHER_SEND_CASE(dtype, ranks)                                                                \
    {                                                                                              \
        SETUP_LAUNCH_CONFIG(num_blocks, kNumThreads, stream);                                      \
        LAUNCH_KERNEL_NON_COOPERATIVE(&cfg,                                                        \
                                      combine_gather_send<dtype, ranks, kNumThreads, kCombineGatherK,       \
                                                       kCombineGatherT>,                                 \
                                      reinterpret_cast<const dtype *>(x), x_rows, src_idx,         \
                                      rank_prefix_matrix, num_slots, hidden, gather_topk,          \
                                      buffer_ptrs, rank, gather_index, gather_topk_ids,            \
                                      gather_weights, topk_weights, num_topk);                     \
    }                                                                                              \
    break
#define COMBINE_GATHER_SEND_DTYPE_CASE(dtype)                                                                 \
    SWITCH_RANKS_WITH_DTYPE(dtype, COMBINE_GATHER_SEND_CASE);                                                 \
    break
    SWITCH_TYPES(COMBINE_GATHER_SEND_DTYPE_CASE);
#undef COMBINE_GATHER_SEND_DTYPE_CASE
#undef COMBINE_GATHER_SEND_CASE

#define COMBINE_GATHER_BARRIER_CASE(ranks)                                                                    \
    {                                                                                              \
        SETUP_LAUNCH_CONFIG(1, kWarpSize, stream);                                                 \
        LAUNCH_KERNEL_NON_COOPERATIVE(&cfg, combine_gather_barrier<ranks>, barrier_signal_ptrs,       \
                                      rank);                                                       \
    }                                                                                              \
    break
    SWITCH_RANKS(COMBINE_GATHER_BARRIER_CASE);
#undef COMBINE_GATHER_BARRIER_CASE

#define COMBINE_GATHER_REDUCE_CASE(dtype, ranks)                                                              \
    {                                                                                              \
        SETUP_LAUNCH_CONFIG(num_blocks, kNumThreads, stream);                                      \
        LAUNCH_KERNEL_NON_COOPERATIVE(&cfg, combine_gather_reduce<dtype, ranks, kNumThreads>,         \
                                      reinterpret_cast<dtype *>(recv_x),                           \
                                      reinterpret_cast<const dtype *>(bias_0),                     \
                                      reinterpret_cast<const dtype *>(bias_1), send_head,          \
                                      num_recv_tokens, num_slots, hidden, buffer_ptrs, rank,       \
                                      recv_topk_weights, num_topk);                                \
    }                                                                                              \
    break
#define COMBINE_GATHER_REDUCE_DTYPE_CASE(dtype)                                                               \
    SWITCH_RANKS_WITH_DTYPE(dtype, COMBINE_GATHER_REDUCE_CASE);                                               \
    break
    SWITCH_TYPES(COMBINE_GATHER_REDUCE_DTYPE_CASE);
#undef COMBINE_GATHER_REDUCE_DTYPE_CASE
#undef COMBINE_GATHER_REDUCE_CASE
}

void combine(hipDataType type, void *recv_x, float *recv_topk_weights, const void *x,
             const float *topk_weights, const void *bias_0, const void *bias_1, const int *src_idx,
             const int *rank_prefix_matrix, const int *channel_prefix_matrix, int *send_head,
             int num_tokens, int num_recv_tokens, int hidden, int num_topk, void **buffer_ptrs,
             int rank, int num_ranks, hipStream_t stream, int num_sms, int num_max_send_tokens,
             int num_recv_buffer_tokens) {
    constexpr int kNumThreads = 1024;

#define COMBINE_LAUNCH_CASE(dtype, ranks)                                                          \
    {                                                                                              \
        LAUNCH_KERNEL_NON_COOPERATIVE(                                                             \
            &cfg, combine<dtype, ranks, kNumThreads, false>, reinterpret_cast<dtype *>(recv_x),    \
            recv_topk_weights, reinterpret_cast<const dtype *>(x), topk_weights,                   \
            reinterpret_cast<const dtype *>(bias_0), reinterpret_cast<const dtype *>(bias_1),      \
            src_idx, rank_prefix_matrix, channel_prefix_matrix, send_head, num_tokens,             \
            num_recv_tokens, hidden, num_topk, buffer_ptrs, rank, num_max_send_tokens,             \
            num_recv_buffer_tokens);                                                               \
    }                                                                                              \
    break
#define COMBINE_DTYPE_LAUNCH_CASE(dtype)                                                           \
    SWITCH_FULL_WARP_RANKS_WITH_DTYPE(dtype, COMBINE_LAUNCH_CASE);                                 \
    break

    // Even-numbered blocks for sending, odd-numbered blocks for receiving
    EP_HOST_ASSERT(num_sms % 2 == 0);
    EP_HOST_ASSERT(kNumThreads >= num_ranks * kWarpSize);
    SETUP_LAUNCH_CONFIG(num_sms, kNumThreads, stream);
    SWITCH_TYPES(COMBINE_DTYPE_LAUNCH_CASE);
#undef COMBINE_DTYPE_LAUNCH_CASE
#undef COMBINE_LAUNCH_CASE
}

void combine_super_node(hipDataType type, void *recv_x, float *recv_topk_weights,
                        const void *x, const float *topk_weights, const void *bias_0,
                        const void *bias_1, const int *src_idx,
                        const int *rank_prefix_matrix, const int *channel_prefix_matrix,
                        int *send_head, int num_tokens, int num_recv_tokens, int hidden,
                        int num_topk, void **buffer_ptrs, int rank, int num_ranks,
                        hipStream_t stream, int num_sms, int num_max_send_tokens,
                        int num_recv_buffer_tokens) {
    const int num_threads = num_ranks == 40 ? 640 : 1024;

#define COMBINE_SUPER_NODE_LAUNCH_CASE(dtype, ranks)                                               \
    {                                                                                              \
        LAUNCH_KERNEL_NON_COOPERATIVE(                                                             \
            &cfg, combine<dtype, ranks, (ranks == 40 ? 640 : 1024), true>,                    \
            reinterpret_cast<dtype *>(recv_x),                                                 \
            recv_topk_weights, reinterpret_cast<const dtype *>(x), topk_weights,                   \
            reinterpret_cast<const dtype *>(bias_0), reinterpret_cast<const dtype *>(bias_1),      \
            src_idx, rank_prefix_matrix, channel_prefix_matrix, send_head, num_tokens,             \
            num_recv_tokens, hidden, num_topk, buffer_ptrs, rank, num_max_send_tokens,             \
            num_recv_buffer_tokens);                                                               \
    }                                                                                              \
    break
#define COMBINE_SUPER_NODE_DTYPE_LAUNCH_CASE(dtype)                                                \
    SWITCH_RANKS_WITH_DTYPE(dtype, COMBINE_SUPER_NODE_LAUNCH_CASE);                                \
    break

    EP_HOST_ASSERT(num_sms % 2 == 0);
    EP_HOST_ASSERT(num_ranks <= NUM_MAX_MNNVL_PEERS);
    EP_HOST_ASSERT(num_threads >= num_ranks * (num_ranks == 40 ? 16 : kEmulatedWarpSize));
    SETUP_LAUNCH_CONFIG(num_sms, num_threads, stream);
    SWITCH_TYPES(COMBINE_SUPER_NODE_DTYPE_LAUNCH_CASE);
#undef COMBINE_SUPER_NODE_DTYPE_LAUNCH_CASE
#undef COMBINE_SUPER_NODE_LAUNCH_CASE
}

} // namespace intranode

} // namespace deep_ep
