// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include "../configs.cuh"
#include "../exception.cuh"
#include "../launch.cuh"
#include "../buffer.cuh"
#include "../utils.cuh"
#include <cstdlib>
#include <cstdio>
#include <iostream>
#include <algorithm>
#include <vector>
#include <string>

// Four-node Combine has sparse per-token rank masks (balanced/hca_hot: two
// contributors per destination node), so it iterates set bits.  The 2N
// specialization keeps the original unrolled scan because its fixed-cost
// dynamic bit walk regresses the short path.
#include "hip/hip_runtime.h"

#include "../shmem_wrapper.cuh"
#include "../internode_ll_logfmt.cuh"
#include "layered_peer_wire_abi.cuh"
#include "layered_peer_cost_model.cuh"

namespace deep_ep {

namespace internode_ll {
namespace layered_adaptive_detail {
inline bool test_peer_layout_telemetry_enabled() {
    const char* value =
        std::getenv("DEEPEP_TEST_LL_PEER_LAYOUT_TELEMETRY");
    return value != nullptr && std::atoi(value) != 0;
}

inline bool test_force_dispatch_adaptive_enabled() {
    const char* allow = std::getenv("DEEPEP_TEST_ALLOW_FORCE_ROUTE_MODE");
    const char* value = std::getenv("DEEPEP_TEST_FORCE_DISPATCH_ADAPTIVE");
    return allow != nullptr && std::atoi(allow) != 0 &&
        value != nullptr && std::atoi(value) != 0;
}

inline bool test_force_dispatch_compact_enabled() {
    const char* value = std::getenv("DEEPEP_TEST_FORCE_DISPATCH_COMPACT");
    return test_force_dispatch_adaptive_enabled() && value != nullptr &&
        std::atoi(value) != 0;
}

__device__ __forceinline__ uint64_t get_nvl_buffer_p2p_ptr(
    const uint64_t* nvl_buffer_ptrs, int dst_rank, int low_latency_buffer_idx,
    size_t send_buffer_stride, size_t recv_buffer_stride, size_t member_offset,
    uint64_t member_base, uint64_t member_ptr,
    bool use_hdp = false) {
    const int idx = use_hdp ? (NUM_MAX_NVL_PEERS + dst_rank % NUM_MAX_NVL_PEERS)
                            : (dst_rank % NUM_MAX_NVL_PEERS);
    const size_t stride = use_hdp ? send_buffer_stride : recv_buffer_stride;
    return nvl_buffer_ptrs[idx] +
           static_cast<size_t>(low_latency_buffer_idx) * stride +
           member_offset + (member_ptr - member_base);
}

__device__ void grid_barrier(
        int* global_counter, int num_blocks, bool dispatch = true,
        int barrierOrder = 0, int magic = 0, int rank = 0,
        int num_tokens = 0, int num_max_dispatch_tokens_per_rank = 0,
        int num_experts = 0, int num_ranks = 0, int num_topk = 0,
        int hidden = 0) {
    volatile int ret;
    __syncthreads();
    __threadfence();
    if (threadIdx.x == 0 ) {
        ret = __hip_atomic_fetch_add(&global_counter[0], 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int current_counter = __hip_atomic_load(global_counter, __ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT);
        while (current_counter < num_blocks) {
            current_counter = __hip_atomic_load(global_counter, __ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT);
            __builtin_amdgcn_s_sleep(NUM_WAIT_CYCLES_TIMES_64);
        };
    }
    __syncthreads();
}

__device__ __forceinline__ void
internode_ll_putmem_nbi(void* dst_ptr, void* src_ptr,
                        int num_ranks, int dst_rank, int expert_idx,
                        int msg_bytes) {
#if defined(FORCE_DUSHMEM_API)
        internode::shmemx_int8_put_nbi_warp(
            reinterpret_cast<signed char*>(dst_ptr), reinterpret_cast<signed char*>(src_ptr),
            msg_bytes, dst_rank);
#else
    #if defined(ROCM_DISABLE_MULTIQP)
        internode::shmemx_int8_put_nbi_warp(
            reinterpret_cast<signed char*>(dst_ptr), reinterpret_cast<signed char*>(src_ptr),
            msg_bytes, dst_rank);
    #else
        internode::shmemx_int8_put_nbi_warp_dp(
            reinterpret_cast<signed char*>(dst_ptr), reinterpret_cast<signed char*>(src_ptr),
            msg_bytes, (expert_idx + 1) * num_ranks + dst_rank, dst_rank);
    #endif
#endif // defined(FORCE_DUSHMEM_API)
}

__device__ __forceinline__ void
internode_ll_long_atomic_add(long* dest, const long &value,
                             int num_ranks, int dst_rank, int expert_idx) {
#if defined(FORCE_DUSHMEM_API)
        internode::shmem_long_atomic_add(dest, value, dst_rank);
#else
        #if defined(ROCM_DISABLE_MULTIQP)
        internode::shmem_long_atomic_add(dest, value, dst_rank);
        #else
        internode::shmem_long_atomic_add_dp(dest, value,
            (expert_idx + 1) * num_ranks + dst_rank, dst_rank);
        #endif
#endif // defined(FORCE_DUSHMEM_API)
}

__device__ __forceinline__ void
internode_ll_long_atomic_add_thread(long* dest, const long &value,
                                    int num_ranks, int dst_rank, int expert_idx) {
#if defined(ROCM_DISABLE_MULTIQP)
    internode::shmem_long_atomic_add(dest, value, dst_rank);
#else
    internode::shmem_long_atomic_add_dp_thread(dest, value,
        (expert_idx + 1) * num_ranks + dst_rank, dst_rank);
#endif
}


} // namespace layered_adaptive_detail
} // namespace internode_ll
} // namespace deep_ep
