// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include "api.cuh"
#include "utils.cuh"

namespace deep_ep {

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

namespace internode {

// One wave covers all local experts (at most 512 experts per 8-rank node).
__device__ __forceinline__ void init_scatter_counters(int *counters, int count, int experts, int lane) {
    int prefix = count;
    for (int delta = 1; delta < kWarpSize; delta *= 2) {
        int prev = shfl_sync(prefix, lane >= delta ? lane - delta : 0);
        if (lane >= delta)
            prefix += prev;
    }
    if (lane < experts)
        counters[lane] = prefix - count;
}

// The forwarder has already masked non-local routes and converted global IDs to local IDs.
// Fixed-capacity layout: grant aligned expert blocks in expert order, then publish the
// truncated counts only after the row cursors and limits are visible to the receiver.
__device__ __forceinline__ void init_scatter_overflow(
        int *counters, int *limits, int *stats, int *host_counts,
        int aligned, int raw, int experts, int alignment, int capacity, int lane) {
    int acc = 0;
    for (int e = 0; e < experts; ++e) {
        const int need = shfl_sync(aligned, e);
        const int raw_need = shfl_sync(raw, e);
        int grant = 0;
        if (acc + need <= capacity) {
            grant = need;
        } else {
            const int rem = capacity - acc;
            grant = rem >= alignment ? rem / alignment * alignment : 0;
        }
        const int kept = min(raw_need, grant);
        if (lane == 0) {
            counters[e] = acc;
            limits[e] = acc + kept;
            if (stats) {
                stats[e] = acc;
                stats[experts + e] = kept;
                stats[2 * experts + e] = grant;
                stats[3 * experts + e] = need;
            }
            memory_fence_gpu();
            if (host_counts) {
                // Exact-count mode publishes host counts for the CPU allocator. Graph mode skips
                // this handshake: host resets are not replayed and would deadlock the device.
                while (ld_volatile_global(host_counts + e) != -1)
                    ;
                host_counts[e] = grant;
            }
        }
        acc += grant;
    }
}

__device__ __forceinline__ void scatter_token(const ScatterArgs &scatter, const int4 *src,
        const int *ids, const float *weights, int64_t *recv_ids, float *recv_weights,
        int64_t token, int topk, int hidden_int4, int lane) {
    int row = -1;
    if (lane < topk) {
        const int expert = ld_nc_global(ids + lane);
        const float weight = ld_nc_global(weights + lane);
        if (expert >= 0) {
            row = atomicAdd(scatter.counters + expert, 1);
            EP_DEVICE_ASSERT(row >= 0 and row < scatter.rows);
            if (scatter.m_indices)
                scatter.m_indices[row] = expert;
            if (scatter.weights)
                scatter.weights[row] = weight;
        }
        const auto offset = token * topk + lane;
        scatter.index[offset] = row;
        st_na_global(recv_ids + offset, static_cast<int64_t>(expert));
        st_na_global(recv_weights + offset, weight);
    }
    for (int k = 0; k < topk; ++k) {
        int dst = shfl_sync(row, k);
        if (dst >= 0) {
            UNROLLED_WARP_COPY(2, lane, hidden_int4, scatter.x + static_cast<int64_t>(dst) * hidden_int4,
                               src, ld_nc_global, st_na_global);
        }
    }
}

// Overflow mode uses a bounded CAS claim instead of an unbounded atomicAdd. A route that
// reaches its expert's valid-row limit keeps its expert ID but gets index -1 and weight 0.
__device__ __forceinline__ void scatter_token_drop(
        const ScatterArgs &scatter, const int4 *src,
        const int *ids, const float *weights, int64_t *recv_ids, float *recv_weights,
        int64_t token, int topk, int hidden_int4, int lane) {
    int row = -1;
    if (lane < topk) {
        const int expert = ld_nc_global(ids + lane);
        const float weight = ld_nc_global(weights + lane);
        if (expert >= 0) {
            const int limit = ld_relaxed_global(scatter.limits + expert);
            EP_DEVICE_ASSERT(limit >= 0 and limit <= scatter.rows);
            int old = ld_relaxed_global(scatter.counters + expert);
            while (true) {
                if (old >= limit) {
                    row = -1;
                    break;
                }
                const int assumed = atomicCAS(scatter.counters + expert, old, old + 1);
                if (assumed == old) {
                    row = old;
                    break;
                }
                old = assumed;
            }
        }
        const auto offset = token * topk + lane;
        scatter.index[offset] = row;
        st_na_global(recv_ids + offset, static_cast<int64_t>(expert));
        st_na_global(recv_weights + offset, row >= 0 ? weight : 0.0f);
        if (row >= 0) {
            if (scatter.m_indices)
                scatter.m_indices[row] = expert;
            if (scatter.weights)
                scatter.weights[row] = weight;
        }
    }
    for (int k = 0; k < topk; ++k) {
        const int dst = shfl_sync(row, k);
        if (dst >= 0) {
            UNROLLED_WARP_COPY(2, lane, hidden_int4,
                               scatter.x + static_cast<int64_t>(dst) * hidden_int4,
                               src, ld_nc_global, st_na_global);
        }
    }
}

// Cached dispatch carries only a new payload. Reuse the forward-generated expert-major rows
// without reading routing metadata, allocating rows, or rewriting indices and per-row weights.
__device__ __forceinline__ void scatter_replay_token(const ScatterArgs &scatter, const int4 *src,
                                                      int64_t token, int hidden_int4, int lane) {
    int row = -1;
    if (lane < scatter.topk) {
        row = __ldg(scatter.index + token * scatter.topk + lane);
        EP_DEVICE_ASSERT(row >= -1 and row < scatter.rows);
    }
    for (int k = 0; k < scatter.topk; ++k) {
        const int dst = shfl_sync(row, k);
        if (dst >= 0) {
            UNROLLED_WARP_COPY(2, lane, hidden_int4,
                               scatter.x + static_cast<int64_t>(dst) * hidden_int4,
                               src, ld_nc_global, st_na_global);
        }
    }
}

template <typename dtype_t>
__device__ __forceinline__ void gather_token(const GatherArgs &gather, int4 *dst, const int4 *src,
                                             int64_t token, int hidden_int4, int lane) {
    const auto offset = token * gather.topk + lane;
    int row = -1;
    float weight = 0.f;
    if (lane < gather.topk and __ldg(gather.ids + offset) >= 0) {
        row = __ldg(gather.index + offset);
        EP_DEVICE_ASSERT(row < gather.rows);
        weight = __ldg(gather.weights + offset);
    }
    fused_gather_store<dtype_t, kCombineGatherK, kCombineGatherT>(
        dst, src, hidden_int4, gather.topk, row, weight, lane);
}

} // namespace internode
} // namespace deep_ep
