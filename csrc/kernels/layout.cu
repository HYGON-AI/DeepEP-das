// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "api.cuh"
#include "launch.cuh"

namespace deep_ep {

namespace layout {

// Single-pass dispatch layout, adapted from dpep_layout_v1. Each token contributes
// once per selected expert, but only once per distinct intranode destination rank.
namespace {
constexpr int kThreads = kHistogramThreads;
constexpr int kMaxBlocks = 80;

template <bool kEP2Top8>
__global__ void layout_histogram(const int64_t *__restrict__ topk, int *__restrict__ per_rank,
                                 int *__restrict__ per_expert,
                                 bool *__restrict__ in_rank, int64_t *__restrict__ scratch,
                                 int tokens, int top_k, int ranks, int experts) {
    extern __shared__ int hist[];
    const int tid = threadIdx.x;
    const int nr = kEP2Top8 ? 2 : ranks;
    const int ne = kEP2Top8 ? 256 : experts;
    const int k = kEP2Top8 ? 8 : top_k;
    const int size = ne + nr;
    for (int i = tid; i < size; i += kThreads)
        hist[i] = 0;
    __syncthreads();

    for (int t = blockIdx.x * kThreads + tid; t < tokens; t += gridDim.x * kThreads) {
        unsigned mask = 0;
        const auto *row = topk + static_cast<int64_t>(t) * k;
        for (int j = 0; j < k; ++j) {
            const int e = static_cast<int>(row[j]);
            if (static_cast<unsigned>(e) < static_cast<unsigned>(ne)) {
                atomicAdd(hist + e, 1);
                mask |= 1u << (e / (ne / nr));
            }
        }
        auto *dst = in_rank + static_cast<int64_t>(t) * nr;
        for (int r = 0; r < nr; ++r) {
            const bool hit = (mask >> r) & 1u;
            dst[r] = hit;
            if constexpr (kEP2Top8) {
                // Aggregate the two hot bins once per wave, including a partial tail.
                const int count = __popcll(__ballot(hit));
                if (tid % warpSize == 0)
                    atomicAdd(hist + ne + r, count);
            } else if (hit) {
                atomicAdd(hist + ne + r, 1);
            }
        }
    }
    __syncthreads();

    // One 64-bit atomic per bin per block, including empty bins. High bits
    // count arrivals, low bits sum the non-negative int32 counts. The final
    // contributor owns this bin: it writes the result and resets its slot.
    // No inter-block spin, global fence or separate last-block pass is needed.
    for (int i = tid; i < size; i += kThreads) {
        int value = hist[i];
        if (gridDim.x > 1) {
            auto *slot = reinterpret_cast<unsigned long long *>(scratch) + i;
            const auto old = atomicAdd(slot, (1ull << 32) | static_cast<unsigned>(value));
            if ((old >> 32) != gridDim.x - 1)
                continue;
            value += static_cast<int>(old & 0xffffffffu);
            *slot = 0;
        }
        if (i < ne)
            per_expert[i] = value;
        else
            per_rank[i - ne] = value;
    }
}
} // namespace

template <int kNumThreads, int kNumExpertsPerSM, int kNumRanksPerSM>
__global__ void get_dispatch_layout(const int64_t *topk_idx, int *num_tokens_per_rank,
                                    int *num_tokens_per_rdma_rank, int *num_tokens_per_expert,
                                    bool *is_token_in_rank, int num_tokens, int num_topk,
                                    int num_ranks, int num_experts) {
    auto sm_id     = static_cast<int>(blockIdx.x);
    auto thread_id = static_cast<int>(threadIdx.x);

    // Count expert statistics
    __shared__ int num_tokens_per_expert_per_thread[kNumThreads][kNumExpertsPerSM];
    int            expert_begin_idx = sm_id * kNumExpertsPerSM,
        expert_end_idx              = min(expert_begin_idx + kNumExpertsPerSM, num_experts);
    if (expert_begin_idx < expert_end_idx) {
// Per-thread count
#pragma unroll
        for (int i = 0; i < kNumExpertsPerSM; ++i)
            num_tokens_per_expert_per_thread[thread_id][i] = 0;
#pragma unroll
        for (int i = thread_id; i < num_tokens; i += kNumThreads) {
            auto shifted_topk_idx = topk_idx + i * num_topk;
#pragma unroll
            for (int j = 0, expert_idx; j < num_topk; ++j) {
                expert_idx = static_cast<int>(shifted_topk_idx[j]);
                if (expert_begin_idx <= expert_idx and expert_idx < expert_end_idx)
                    ++num_tokens_per_expert_per_thread[thread_id][expert_idx - expert_begin_idx];
            }
        }
        __syncthreads();

        // Sum up
        EP_STATIC_ASSERT(kNumExpertsPerSM <= kNumThreads, "Too many experts per SM");
        if (expert_begin_idx + thread_id < expert_end_idx) {
            int sum = 0;
#pragma unroll
            for (int i = 0; i < kNumThreads; ++i)
                sum += num_tokens_per_expert_per_thread[i][thread_id];
            num_tokens_per_expert[expert_begin_idx + thread_id] = sum;
        }
        return;
    }

    if (num_tokens_per_rdma_rank != nullptr)
        EP_DEVICE_ASSERT(num_ranks % NUM_MAX_NVL_PEERS == 0 and num_ranks > NUM_MAX_NVL_PEERS);

    // Count rank statistics
    constexpr int  kNumRDMARanksPerSM = kNumRanksPerSM / NUM_MAX_NVL_PEERS;
    __shared__ int num_tokens_per_rank_per_thread[kNumThreads][kNumRanksPerSM];
    __shared__ int num_tokens_per_rdma_rank_per_thread[kNumThreads][kNumRDMARanksPerSM];
    auto           sm_begin       = (num_experts + kNumExpertsPerSM - 1) / kNumExpertsPerSM;
    int            rank_begin_idx = (sm_id - sm_begin) * kNumRanksPerSM,
        rank_end_idx              = min(rank_begin_idx + kNumRanksPerSM, num_ranks);
    int rdma_rank_begin_idx       = rank_begin_idx / NUM_MAX_NVL_PEERS,
        rdma_rank_end_idx         = rank_end_idx / NUM_MAX_NVL_PEERS;
    if (rank_begin_idx < rank_end_idx) {
        const auto num_expert_per_rank = num_experts / num_ranks;
        auto       expert_begin        = rank_begin_idx * num_expert_per_rank;
        auto       expert_end          = rank_end_idx * num_expert_per_rank;

// Per-thread count
#pragma unroll
        for (int i = 0; i < kNumRanksPerSM; ++i)
            num_tokens_per_rank_per_thread[thread_id][i] = 0;
#pragma unroll
        for (int i = 0; i < kNumRDMARanksPerSM; ++i)
            num_tokens_per_rdma_rank_per_thread[thread_id][i] = 0;
#pragma unroll
        for (int i = thread_id; i < num_tokens; i += kNumThreads) {
            auto shifted_topk_idx           = topk_idx + i * num_topk;
            int  is_in_rank[kNumRanksPerSM] = {0}, is_in_rdma_rank[kNumRDMARanksPerSM] = {0};
#pragma unroll
            for (int j = 0, expert_idx, rank_idx; j < num_topk; ++j) {
                expert_idx = static_cast<int>(shifted_topk_idx[j]);
                if (expert_begin <= expert_idx and expert_idx < expert_end) {
                    // Count single rank
                    rank_idx = expert_idx / num_expert_per_rank - rank_begin_idx;
                    is_in_rank[rank_idx]++, is_in_rdma_rank[rank_idx / NUM_MAX_NVL_PEERS]++;
                }
            }

            auto shifted_is_token_in_rank = is_token_in_rank + i * num_ranks;
#pragma unroll
            for (int j = 0; j + rank_begin_idx < rank_end_idx; ++j) {
                shifted_is_token_in_rank[j + rank_begin_idx] = (is_in_rank[j] > 0);
                num_tokens_per_rank_per_thread[thread_id][j] += (is_in_rank[j] > 0);
            }

#pragma unroll
            for (int j = 0; j + rdma_rank_begin_idx < rdma_rank_end_idx; ++j)
                num_tokens_per_rdma_rank_per_thread[thread_id][j] += (is_in_rdma_rank[j] > 0);
        }
        __syncthreads();

        // Sum up
        EP_STATIC_ASSERT(kNumRanksPerSM <= kNumThreads, "Too many ranks per SM");
        if (rank_begin_idx + thread_id < rank_end_idx) {
            int sum = 0;
#pragma unroll
            for (int i = 0; i < kNumThreads; ++i)
                sum += num_tokens_per_rank_per_thread[i][thread_id];
            num_tokens_per_rank[rank_begin_idx + thread_id] = sum;
        }

        if (num_tokens_per_rdma_rank != nullptr and
            rdma_rank_begin_idx + thread_id < rdma_rank_end_idx) {
            int sum = 0;
#pragma unroll
            for (int i = 0; i < kNumThreads; ++i)
                sum += num_tokens_per_rdma_rank_per_thread[i][thread_id];
            num_tokens_per_rdma_rank[rdma_rank_begin_idx + thread_id] = sum;
        }
    }
}

void get_dispatch_layout(const int64_t *topk_idx, int *num_tokens_per_rank,
                         int *num_tokens_per_rdma_rank, int *num_tokens_per_expert,
                         bool *is_token_in_rank, int num_tokens, int num_topk, int num_ranks,
                         int num_experts, hipStream_t stream, bool allow_histogram, int64_t *scratch) {
    if (allow_histogram && use_histogram(num_ranks, num_experts) && (num_tokens <= kThreads || scratch)) {
        EP_HOST_ASSERT(num_tokens_per_rdma_rank == nullptr);
        const int blocks = std::max(1, std::min(kMaxBlocks, DIVUP(num_tokens, kThreads)));
        const auto bytes = (num_experts + num_ranks) * sizeof(int);
        const bool ep2 = num_ranks == 2 && num_experts == 256 && num_topk == 8;
        auto kernel = ep2 ? layout_histogram<true> : layout_histogram<false>;
        hipLaunchKernelGGL(kernel, dim3(blocks), dim3(kThreads), bytes, stream,
                           topk_idx, num_tokens_per_rank, num_tokens_per_expert, is_token_in_rank, scratch,
                           num_tokens, num_topk, num_ranks, num_experts);
        CUDA_CHECK(hipGetLastError());
        return;
    }

    constexpr int kNumThreads = 256, kNumExpertsPerSM = 4, kNumRanksPerSM = 8;
    int           num_sms = ((num_experts + kNumExpertsPerSM - 1) / kNumExpertsPerSM) +
                  (num_ranks + kNumRanksPerSM - 1) / kNumRanksPerSM;
    EP_STATIC_ASSERT(kNumRanksPerSM % NUM_MAX_NVL_PEERS == 0, "Invalid number of ranks per SM");

    SETUP_LAUNCH_CONFIG(num_sms, kNumThreads, stream);
    LAUNCH_KERNEL_NON_COOPERATIVE(&cfg, (get_dispatch_layout<kNumThreads, kNumExpertsPerSM, kNumRanksPerSM>),
                  topk_idx, num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert,
                  is_token_in_rank, num_tokens, num_topk, num_ranks, num_experts);
}

} // namespace layout

} // namespace primus_turbo::deep_ep
