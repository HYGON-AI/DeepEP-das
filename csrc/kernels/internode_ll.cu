// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "configs.cuh"
#include "exception.cuh"
#include "launch.cuh"
#include "buffer.cuh"
#include "utils.cuh"
// #include <cooperative_groups.h>
#include <iostream>

#include "hip/hip_runtime.h"

#include "shmem_wrapper.cuh"
#include "internode_ll_logfmt.cuh"

#define XDP_FLUSH_VAL 0x10000
// #define DEEPEP_DEVICE_DEBUG
#define MAX_NODES 8
#define TIMEOUT_NCYCLES 5e10

namespace deep_ep {

namespace internode_ll {
static int call_nums = 0;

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

template <typename dtype_a_t, typename dtype_b_t>
__device__ __forceinline__ dtype_b_t pack2(const dtype_a_t& x, const dtype_a_t& y) {
    EP_STATIC_ASSERT(sizeof(dtype_a_t) * 2 == sizeof(dtype_b_t), "Invalid dtypes");
    dtype_b_t packed;
    auto unpacked_ptr = reinterpret_cast<dtype_a_t*>(&packed);
    unpacked_ptr[0] = x, unpacked_ptr[1] = y;
    return packed;
}

__device__ void grid_barrier(int* global_counter, int num_blocks, bool dispatch = true, int barrierOrder = 0, int magic = 0, int rank = 0,
    int num_tokens = 0, int num_max_dispatch_tokens_per_rank = 0, int num_experts = 0, int num_ranks = 0, int num_topk = 0, int hidden = 0) {
    volatile int ret;
    __syncthreads();
    __threadfence();
    if (threadIdx.x == 0 ) {
        ret = __hip_atomic_fetch_add(&global_counter[0], 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        #ifdef DEEPEP_DEVICE_DEBUG
            long long int start;
            bool isTimeout = false;
            asm volatile("s_memtime %0\n"
                        "s_waitcnt lgkmcnt(0)\n"
                        : "=s"(start) :);
            bool print_log = false;
        #endif
        int current_counter = __hip_atomic_load(global_counter, __ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT);
        while (current_counter < num_blocks) {
            current_counter = __hip_atomic_load(global_counter, __ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT);
            __builtin_amdgcn_s_sleep(NUM_WAIT_CYCLES_TIMES_64);
            #ifdef DEEPEP_DEVICE_DEBUG
                long long int now;
                asm volatile("s_memtime %0\n"
                            "s_waitcnt lgkmcnt(0)\n"
                            : "=s"(now) :);
                if ((now - start) > TIMEOUT_NCYCLES && (!print_log)) {
                    // isTimeout = true;
                    print_log = true;
                    if (dispatch) {
                        printf("rank %d dispatch grid_barrier current_counter %d (wait all num_blocks %d) barrierOrder %d magic %d num_tokens %d (num_max_dispatch_tokens_per_rank %d) num_experts %d num_ranks %d num_topk %d hidden %d TIMEOUT at %s:%d  %s  block(%d,%d,%d) thread(%d,%d,%d)\n", rank, current_counter, num_blocks, barrierOrder, magic, num_tokens, num_max_dispatch_tokens_per_rank, num_experts, num_ranks, num_topk, hidden, __FILE__, __LINE__, __PRETTY_FUNCTION__,
                            blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.x, threadIdx.y, threadIdx.z);
                    } else {
                        printf("rank %d combine grid_barrier current_counter %d (wait all num_blocks %d) barrierOrder %d magic %d TIMEOUT at %s:%d  %s  block(%d,%d,%d) thread(%d,%d,%d)\n", rank, current_counter, num_blocks, barrierOrder, magic, __FILE__, __LINE__, __PRETTY_FUNCTION__,
                        blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.x, threadIdx.y, threadIdx.z);
                    }
                    // break;
                }
            #endif
        };
    }
    __syncthreads();
}

template <typename dtype_t>
__host__ __device__ dtype_t ceil_div(dtype_t a, dtype_t b) {
    return (a + b - 1) / b;
}

struct LowLatencyLaunchConfig {
    int num_sms;
    int num_warp_groups;
    int num_warps_per_group;
    int num_warps;
};

inline LowLatencyLaunchConfig get_low_latency_launch_config(int num_experts,
                                                            int num_device_sms, int preferred_min_num_sms,
                                                            int max_num_sms, int min_num_warps,
                                                            int max_num_warps = 16, int num_nodes = 1) {
    EP_HOST_ASSERT(min_num_warps > 0 and min_num_warps <= max_num_warps);
    EP_HOST_ASSERT(num_nodes > 0);
    EP_HOST_ASSERT(num_experts % num_nodes == 0);

    const int num_local_node_experts = num_experts / num_nodes;
    const int upper_num_sms = num_device_sms < max_num_sms ? num_device_sms : max_num_sms;

    // Prefer balanced exact layouts in the tuned SM range before using a
    // compatibility fallback.
    for (int effective_num_sms = upper_num_sms; effective_num_sms >= preferred_min_num_sms; --effective_num_sms) {
        if (num_experts % effective_num_sms != 0 or effective_num_sms % num_nodes != 0)
            continue;
        const int num_warp_groups = num_experts / effective_num_sms;
        const int num_warps_per_group = num_warp_groups == 0 ? 0 : max_num_warps / num_warp_groups;
        const int num_warps = num_warp_groups * num_warps_per_group;
        if (num_warps_per_group > 0 and
            num_local_node_experts % num_warp_groups == 0 and
            min_num_warps <= num_warps and num_warps >= num_nodes) { // If num_warps is less than num_nodes, the first warp of a different block can also be used to initiate an IBGDA task.
            return {effective_num_sms, num_warp_groups, num_warps_per_group, num_warps};
        }
    }

    if (num_nodes == 1) {
        // Ordinary kernels and single-node layered kernels guard expert indices,
        // so a partially filled last CTA is safe. Use the smallest valid group
        // count to retain active SMs without launching expert-idle CTAs.
        const int min_num_warp_groups = ceil_div(num_experts, upper_num_sms);
        for (int num_warp_groups = min_num_warp_groups;
             num_warp_groups <= max_num_warps; ++num_warp_groups) {
            const int num_warps_per_group = max_num_warps / num_warp_groups;
            const int num_warps = num_warp_groups * num_warps_per_group;
            const int num_sms = ceil_div(num_experts, num_warp_groups);
            if (num_warps_per_group > 0 and min_num_warps <= num_warps and
                num_sms <= upper_num_sms) {
                return {num_sms, num_warp_groups, num_warps_per_group, num_warps};
            }
        }
    } else {
        // Layered kernels divide grouped SMs evenly between nodes. Keep the
        // exact per-node mapping, but allow a lower SM count as a correctness
        // fallback when top-k needs more warps per block.
        const int fallback_upper_num_sms =
            upper_num_sms < preferred_min_num_sms ? upper_num_sms : preferred_min_num_sms - 1;
        for (int effective_num_sms = fallback_upper_num_sms;
             effective_num_sms > 0; --effective_num_sms) {
            if (num_experts % effective_num_sms != 0 or effective_num_sms % num_nodes != 0)
                continue;
            const int num_warp_groups = num_experts / effective_num_sms;
            const int num_warps_per_group =
                num_warp_groups == 0 ? 0 : max_num_warps / num_warp_groups;
            const int num_warps = num_warp_groups * num_warps_per_group;
            if (num_warps_per_group > 0 and
                num_local_node_experts % num_warp_groups == 0 and
                min_num_warps <= num_warps and num_warps >= num_nodes) {
                return {effective_num_sms, num_warp_groups, num_warps_per_group, num_warps};
            }
        }
    }

    EP_HOST_ASSERT(false and "Unsupported low-latency expert layout");
    return {1, 1, max_num_warps, max_num_warps};
}

template <typename dtype_a_t, typename dtype_b_t>
__device__ __forceinline__ void unpack2(const dtype_b_t& packed, dtype_a_t& x, dtype_a_t& y) {
    EP_STATIC_ASSERT(sizeof(dtype_a_t) * 2 == sizeof(dtype_b_t), "Invalid dtypes");
    auto unpacked_ptr = reinterpret_cast<const dtype_a_t*>(&packed);
    x = unpacked_ptr[0], y = unpacked_ptr[1];
}


template <int kNumThreads> __launch_bounds__(kNumThreads, 1)
__global__ void clean_low_latency_buffer(int64_t* clean_0, int num_clean_int_0,
                                         int64_t* clean_1, int num_clean_int_1) {
    // Barrier before cleaning (in case of unfinished chunked EP)
    if (threadIdx.x == 0)
        internode::shmem_device_barrier_all();

    // Clean
    auto thread_id = static_cast<int>(threadIdx.x);
    #pragma unroll
    for (int i = thread_id; i < num_clean_int_0; i += kNumThreads)
        clean_0[i] = 0;
    #pragma unroll
    for (int i = thread_id; i < num_clean_int_1; i += kNumThreads)
        clean_1[i] = 0;

    // Barrier after cleaning (make sure low-latency mode work
    if (threadIdx.x == 0)
        internode::shmem_device_barrier_all();
}

void clean_low_latency_buffer(int64_t* clean_0, int num_clean_int_0,
                              int64_t* clean_1, int num_clean_int_1,
                              hipStream_t stream) {
    constexpr int kNumThreads = 256;

    SETUP_LAUNCH_CONFIG(1, kNumThreads, stream);
    LAUNCH_KERNEL_NON_COOPERATIVE(&cfg, clean_low_latency_buffer<kNumThreads>,
                  clean_0, num_clean_int_0, clean_1, num_clean_int_1);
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

template <int kQuantType, int kNumElemsPerRead, typename SrcT, typename DstT>
__forceinline__ __device__ void pack_quantized_values(
    const SrcT* src_values, float scale, DstT& dst_vec) {

    if constexpr (kQuantType == 1) {
        auto int8_ptr = reinterpret_cast<int8_t*>(&dst_vec);
        #pragma unroll
        for (int j = 0; j < kNumElemsPerRead; ++j) {
            float fp32_value_scaled = static_cast<float>(src_values[j]) * scale;
            int8_ptr[j] = static_cast<int8_t>(nearbyintf(fp32_value_scaled));
        }
    } else {
        auto fp8x2_ptr = reinterpret_cast<__hip_fp8x2_storage_t*>(&dst_vec);
        #pragma unroll
        for (int j = 0; j < kNumElemsPerRead; j += 2) {
            float2 fp32x2 = {static_cast<float>(src_values[j]) * scale, static_cast<float>(src_values[j + 1]) * scale};

            if constexpr (kQuantType == 4) {
                // FP8 E5M2
                fp8x2_ptr[j / 2] = __hip_cvt_float2_to_fp8x2(fp32x2, __HIP_SATFINITE, __HIP_E5M2);
            } else {
                fp8x2_ptr[j / 2] = __hip_cvt_float2_to_fp8x2(fp32x2, __HIP_SATFINITE, __HIP_E4M3);
            }
        }
    }
}

template <int kHidden, int kQuantType=0, int kQuantGroupSize=0, int kMaxNumWarps=16>
__global__ __launch_bounds__(16 * kWarpSize, 1) void
    dispatch(void* packed_recv_x, void* packed_recv_x_scales,
             void* packed_recv_src_info, int64_t* packed_recv_layout_range,
             int* packed_recv_count,
             int* global_atomic_counter,
             void* rdma_recv_x, int64_t* rdma_recv_count, void* rdma_x,
             const void* x, const int64_t* topk_idx,
             int* atomic_counter_per_expert, int* atomic_finish_counter_per_expert,
             int64_t* next_clean, int num_next_clean_int,
             int num_tokens, int num_max_dispatch_tokens_per_rank,
             int num_topk, int num_experts, int rank, int num_ranks,
             int num_warp_groups, int num_warps_per_group,
             bool fp8_round_scale, bool pack_src_info, int phases) {
    enum class QuantType {
        None        = 0,
        Int8        = 1,
        FP8_E4M3    = 2,
        FP8_UE8M0   = 3,
        FP8_E5M2    = 4
    };

    const auto sm_id = static_cast<int>(blockIdx.x);
    const auto thread_id = static_cast<int>(threadIdx.x);
    const auto warp_id = thread_id / kWarpSize, lane_id = get_lane_id();
    const auto num_sms = static_cast<int>(gridDim.x);
    const auto num_warps = num_warp_groups * num_warps_per_group;
    const auto num_local_experts = num_experts / num_ranks;
    const auto warp_group_id = warp_id / num_warps_per_group;
    const auto sub_warp_id = warp_id % num_warps_per_group;
    const auto responsible_expert_idx = sm_id * num_warp_groups + warp_group_id;

    // May extract UE8M0 from the scales
    constexpr bool kUseQuant8Bit = kQuantType > 0;
    constexpr bool kUseUE8M0 = kQuantType == 3; // QuantType::FP8_UE8M0
    using scale_t = std::conditional_t<kUseUE8M0, uint8_t, float>;
    using packed_t = std::conditional_t<kUseUE8M0, uint32_t, float>;
    EP_STATIC_ASSERT(sizeof(packed_t) % sizeof(scale_t) == 0, "Invalid vector length");

    // FP8 staffs
    constexpr int kNumPerChannels = QUANTIZATION_GROUPSIZE;
    constexpr int kNumScales = kHidden / kNumPerChannels;
    const size_t hidden_bytes = kHidden * (kUseQuant8Bit ? sizeof(__hip_fp8_storage_t) : sizeof(hip_bfloat16));
    const size_t hidden_int4 = hidden_bytes / sizeof(int4);

    // Message package: hidden data, FP8 scales, index at source
    // NOTES: currently we have 3 reserved int fields for future use
    using vec_t = typename std::conditional<kUseQuant8Bit, int2, int4>::type;
    constexpr size_t num_bytes_per_msg = sizeof(int4) + 
        (kUseQuant8Bit ? (kHidden + (kQuantGroupSize == 0 ? 4 : kNumScales) * sizeof(float)) : (kHidden * sizeof(hip_bfloat16)));
    EP_STATIC_ASSERT(num_bytes_per_msg % sizeof(int4) == 0, "Invalid message size");
    constexpr size_t num_int4_per_msg = num_bytes_per_msg / sizeof(int4);

    // Expert counts
    __shared__ int shared_num_tokens_sent_per_expert[kMaxNumWarps];

    // Sending phase
    if ((phases & LOW_LATENCY_SEND_PHASE) == 0)
        goto LOW_LATENCY_DISPATCH_RECV;

    // There are 2 kinds of warps in this part:
    // 1. The first-kind warps for FP8 cast and sending top-k tokens
    // 2. The last warp for reading `topk_idx` and count for per-expert information
    if (warp_id < num_warps) {
        constexpr int kNumElemsPerRead = sizeof(int4) / sizeof(hip_bfloat16);
        constexpr int kNumThreadPerGroup = QUANTIZATION_GROUPSIZE / kNumElemsPerRead;
        // EP_DEVICE_ASSERT(kHidden % kNumElemsPerRead == 0);
        EP_STATIC_ASSERT(kNumElemsPerRead * kWarpSize % kNumPerChannels == 0, "Invalid vectorization");
        const auto num_threads = num_warps * kWarpSize;
        constexpr int hidden_bf16_int4 = kHidden / kNumElemsPerRead;

        for (int token_idx = sm_id; token_idx < num_tokens; token_idx += num_sms) {
            const auto x_int4 = reinterpret_cast<const int4*>(x) + token_idx * hidden_bf16_int4;
            const auto rdma_x_src_idx = reinterpret_cast<int*>(reinterpret_cast<uint8_t*>(rdma_x) + token_idx * num_bytes_per_msg);
            const auto rdma_x_vec = reinterpret_cast<vec_t*>(reinterpret_cast<uint8_t*>(rdma_x_src_idx) + sizeof(int4));
            const auto rdma_x_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(rdma_x_vec) + hidden_bytes);

            // Overlap top-k index read and source token index write
            auto dst_expert_idx = warp_id < num_topk ? static_cast<int>(__ldg(topk_idx + token_idx * num_topk + warp_id)) : -1;
            thread_id == 0 ? (*rdma_x_src_idx = token_idx) : 0;

            __shared__ float channel_amaxf[kNumScales];
            if constexpr(kUseQuant8Bit && kQuantGroupSize == 0) {
                if (thread_id < kNumScales) {
                    channel_amaxf[thread_id] = 0.0;
                }
                __syncthreads();
            }

            // FP8 cast
            #pragma unroll
            for (int i = thread_id; i < hidden_bf16_int4; i += num_threads) {
                // Read
                auto int4_value = __ldg(x_int4 + i);

                if constexpr(kUseQuant8Bit) {
                    // Calculate local amax
                    auto bf16_values = reinterpret_cast<hip_bfloat16*>(&int4_value);
                    float fp32_values[kNumElemsPerRead];
                    float amax = 0.0, scale, scale_inv;
                    #pragma unroll
                    for (int j = 0; j < kNumElemsPerRead; ++ j) {
                        fp32_values[j] = static_cast<float>(bf16_values[j]);
                        amax = fmaxf(amax, fabsf(fp32_values[j]));
                    }
                    // Reduce amax and scale
                    EP_STATIC_ASSERT(kNumElemsPerRead * kWarpSize / kNumPerChannels == 4, "Invalid vectorization");
                    amax = warp_reduce_max<kNumThreadPerGroup>(amax);
                    const int scale_offset = i * kNumElemsPerRead / QUANTIZATION_GROUPSIZE;

                    if constexpr(kQuantGroupSize == 0) {
                        channel_amaxf[scale_offset] = fmaxf(amax, channel_amaxf[scale_offset]);
                    } else {
                        calculate_quant8bit_scales<kQuantType>(amax, scale, scale_inv, fp8_round_scale);
                        if (lane_id % kNumThreadPerGroup == 0)
                            rdma_x_scales[scale_offset] = scale_inv;

                        // Cast into send buffer
                        vec_t int2_value;
                        pack_quantized_values<kQuantType, kNumElemsPerRead>(fp32_values, scale, int2_value);
                        rdma_x_vec[i] = int2_value;
                    }
                } else {
                    // Reinterpret-cast is for C++14 compatibility
                    rdma_x_vec[i] = *reinterpret_cast<vec_t*>(&int4_value);
                }
            }
            __syncthreads();

            if constexpr(kUseQuant8Bit && kQuantGroupSize == 0) {
                float amax_per_token = 0.0;
                for (int s = 0; s < kNumScales; s+=kWarpSize) {
                    int src_idx = s + lane_id;
                    float tmp_amaxf = 0;
                    if(src_idx < kNumScales) {
                        tmp_amaxf = channel_amaxf[src_idx];
                    }
                    tmp_amaxf = warp_reduce_max<kWarpSize>(tmp_amaxf);
                    channel_amaxf[0] = fmaxf(tmp_amaxf, channel_amaxf[0]);
                    __syncthreads();
                }
                amax_per_token = channel_amaxf[0];

                float scale, scale_inv;
                calculate_quant8bit_scales<kQuantType>(amax_per_token, scale, scale_inv, fp8_round_scale);
                if (thread_id == 0) {
                    rdma_x_scales[0] = scale_inv;
                }

                for (int i = thread_id; i < hidden_bf16_int4; i += num_threads) {
                    // Read
                    auto int4_value = __ldg(x_int4 + i);
                    auto bf16_values = reinterpret_cast<hip_bfloat16*>(&int4_value);

                    // Cast into send buffer
                    vec_t int2_value;
                    pack_quantized_values<kQuantType, kNumElemsPerRead>(bf16_values, scale, int2_value);
                    rdma_x_vec[i] = int2_value;
                }
                __syncthreads();
            }

            // Issue IBGDA sends
            if (dst_expert_idx >= 0) {
                int slot_idx = lane_id == 0 ? atomicAdd(atomic_counter_per_expert + dst_expert_idx, 1) : 0;
                slot_idx = shfl_sync(slot_idx, 0);
                const auto dst_rank = dst_expert_idx / num_local_experts;
                const auto dst_expert_local_idx = dst_expert_idx % num_local_experts;
                const auto src_ptr = reinterpret_cast<uint64_t>(rdma_x_src_idx);
                const auto dst_ptr = reinterpret_cast<uint64_t>(rdma_recv_x) +
                                     dst_expert_local_idx * num_ranks * num_max_dispatch_tokens_per_rank * num_bytes_per_msg +
                                     rank * num_max_dispatch_tokens_per_rank * num_bytes_per_msg +
                                     slot_idx * num_bytes_per_msg;

                uint64_t p2p_ptr = internode::shmem_get_p2p_ptr((void*)dst_ptr, rank, dst_rank);
                if (p2p_ptr == 0) {  // RDMA
                    internode_ll_putmem_nbi((void*)dst_ptr, (void*)src_ptr,
                                            num_ranks, dst_rank, dst_expert_local_idx,
                                            num_bytes_per_msg);
                } else {
                    // NOTES: only 2 load iterations for 7K hidden with 8 unrolls
                    const auto* src_int4_ptr = reinterpret_cast<const int4*>(src_ptr);
                    const auto* dst_int4_ptr = reinterpret_cast<int4*>(p2p_ptr);
                    UNROLLED_WARP_COPY_LL(8, lane_id, num_int4_per_msg, dst_int4_ptr, src_int4_ptr, ld_nc_global, st_na_global);
                }

                // Increase counter after finishing
                syncwarp();
                lane_id == 0 ? atomic_add_release_global(atomic_finish_counter_per_expert + dst_expert_idx, 1) : 0;
            }
        }
    }
    if (warp_id == num_warps - 1) {
        // EP_DEVICE_ASSERT(num_sms > 1);
        if (sm_id == 0) {
            // The first SM is also responsible for checking QPs
            // The first SM is also responsible for cleaning the next buffer
            #pragma unroll
            for (int i = lane_id; i < num_next_clean_int; i += kWarpSize)
                next_clean[i] = 0;

            // Notify before executing `int_p`
            syncwarp();
            #pragma unroll
            for (int i = lane_id; i < num_experts; i += kWarpSize)
                atomic_add_release_global(atomic_finish_counter_per_expert + i, FINISHED_SUM_TAG);
        }
        // This SM should be responsible for some destination experts, read `topk_idx` for them
        int expert_count[kMaxNumWarps] = {0};
        const auto expert_begin_idx = sm_id * num_warp_groups;
        const auto expert_end_idx = min(expert_begin_idx + num_warp_groups, num_experts);

        // Per lane count
        #pragma unroll 8
        for (int i = lane_id; i < num_tokens * num_topk; i += kWarpSize) {
            auto idx = static_cast<int>(__ldg(topk_idx + i));
            if (idx >= expert_begin_idx and idx < expert_end_idx)
                expert_count[idx - expert_begin_idx] ++;
        }

        // Warp reduce
        #pragma unroll
        for (int i = expert_begin_idx; i < expert_end_idx; ++ i) {
            auto sum = warp_reduce_sum(expert_count[i - expert_begin_idx]);
            if (lane_id == 0) {
                shared_num_tokens_sent_per_expert[i - expert_begin_idx] = sum;
                atomic_add_release_global(atomic_finish_counter_per_expert + i, FINISHED_SUM_TAG - sum);
            }
        }
    }
    __syncthreads();

    // Issue count sends
    if (responsible_expert_idx < num_experts and sub_warp_id == 0 and lane_id == 0) {
        const auto dst_rank = responsible_expert_idx / num_local_experts;
        const auto dst_expert_local_idx = responsible_expert_idx % num_local_experts;
        const auto num_tokens_sent = shared_num_tokens_sent_per_expert[responsible_expert_idx - sm_id * num_warp_groups];

        // Wait local sends issued and send expert counts
        while (ld_acquire_global(atomic_finish_counter_per_expert + responsible_expert_idx) != FINISHED_SUM_TAG * 2);

        auto dst_ptr = rdma_recv_count + dst_expert_local_idx * num_ranks + rank;
        uint64_t p2p_ptr = internode::shmem_get_p2p_ptr((void*)dst_ptr, rank, dst_rank);
        if (p2p_ptr == 0) {  // RDMA
            internode_ll_long_atomic_add(dst_ptr, -num_tokens_sent - 1, 
                                         num_ranks, dst_rank, dst_expert_local_idx);
        } else {
            st_na_release(reinterpret_cast<int *>(p2p_ptr), -num_tokens_sent - 1);
        }

        // Clean workspace for next use
        atomic_counter_per_expert[responsible_expert_idx] = 0;
        atomic_finish_counter_per_expert[responsible_expert_idx] = 0;

        // Clean `packed_recv_count`
        if (dst_rank == 0)
            packed_recv_count[dst_expert_local_idx] = 0;
    }
    syncwarp();

    // Receiving phase
LOW_LATENCY_DISPATCH_RECV:
    if ((phases & LOW_LATENCY_RECV_PHASE) == 0)
        return;

    // For send-and-recv kernels, we need a grid sync for making `packed_recv_count` visible
    if (phases & LOW_LATENCY_SEND_PHASE){
        grid_barrier(global_atomic_counter, num_sms);
    }

    // 16 is the max possible number of warps in HCU devices
    constexpr int num_sync_large_iteration = kMaxNumWarps ;
    __shared__ volatile int sync_large_warp_counters[num_sync_large_iteration];

    #pragma unroll
    for (int i = thread_id; i < num_sync_large_iteration; i += blockDim.x) {
        sync_large_warp_counters[i] = 0;
    }
    __syncthreads();

    // Receiving and packing
    if (responsible_expert_idx < num_experts) {
        const auto src_rank = responsible_expert_idx / num_local_experts;
        const auto local_expert_idx = responsible_expert_idx % num_local_experts;
        const auto rdma_recv_x_uint8 = reinterpret_cast<uint8_t*>(rdma_recv_x) +
                                       local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank * num_bytes_per_msg +
                                       src_rank * num_max_dispatch_tokens_per_rank * num_bytes_per_msg;
        const auto recv_x_int4 = reinterpret_cast<int4*>(packed_recv_x) +
                                 local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank * hidden_int4;
        const int recv_src_info_offset = local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank;
        const auto recv_range = packed_recv_layout_range + local_expert_idx * num_ranks;
        const auto num_aligned_scales = ALIGN<int>(kNumScales, sizeof(float) / sizeof(scale_t));
        const auto recv_x_scales = static_cast<scale_t*>(packed_recv_x_scales) +
                                   local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank *
                                       (kQuantGroupSize == 0 ? 1 : num_aligned_scales);

        // Shared between sub-warps in warp groups
        __shared__ int shared_num_recv_tokens[kMaxNumWarps], shared_recv_token_begin_idx[kMaxNumWarps];

        // Wait tokens to arrive
        // NOTES: using sub-warp 1 to overlap with sub-warp 0
        int num_recv_tokens, recv_token_begin_idx;
        // EP_DEVICE_ASSERT(num_warps_per_group > 1);

        const auto recv_wait_warp_id = num_warps_per_group > 1 ? 1 : 0;
        if (sub_warp_id == recv_wait_warp_id and lane_id == 0) {
            while ((num_recv_tokens = ld_acquire_global(reinterpret_cast<int*>(rdma_recv_count + local_expert_idx * num_ranks + src_rank))) == 0);
            num_recv_tokens = -num_recv_tokens - 1;
            recv_token_begin_idx = atomicAdd(packed_recv_count + local_expert_idx, num_recv_tokens);
            shared_num_recv_tokens[warp_group_id] = num_recv_tokens;
            shared_recv_token_begin_idx[warp_group_id] = recv_token_begin_idx;
            recv_range[src_rank] = pack2<int, int64_t>(num_recv_tokens, recv_token_begin_idx);
        }

        // no needs to reset because there is no iteration
        if (lane_id == 0){
            volatile int ret = __hip_atomic_fetch_add(&sync_large_warp_counters[warp_group_id], 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
        }
        syncwarp();

        while (sync_large_warp_counters[warp_group_id] < num_warps_per_group);
        num_recv_tokens = shared_num_recv_tokens[warp_group_id];
        recv_token_begin_idx = shared_recv_token_begin_idx[warp_group_id];

        // Copy tokens
        EP_STATIC_ASSERT(kNumScales <= 64, "Invalid hidden size");
        for (int i = sub_warp_id; i < num_recv_tokens; i += num_warps_per_group) {
            // Copy source info
            const auto src_src_idx = reinterpret_cast<int*>(rdma_recv_x_uint8 + i * num_bytes_per_msg);
            if (lane_id == 0) {
                const int src_idx = ld_nc_global(src_src_idx);
                const int dst_idx =
                    recv_src_info_offset + recv_token_begin_idx + i;

                if (pack_src_info) {
                    // low 32 bits: source token index
                    // high 32 bits: source rank
                    static_cast<int64_t*>(packed_recv_src_info)[dst_idx] =
                        pack2<int, int64_t>(src_idx, src_rank);
                } else {
                    static_cast<int*>(packed_recv_src_info)[dst_idx] = src_idx;
                }
            }
            syncwarp();

            // Copy data
            // NOTES: only 2 load iterations for 7K hidden with 7 unrolls
            const auto src_data = reinterpret_cast<int4*>(reinterpret_cast<uint8_t*>(src_src_idx) + sizeof(int4));
            const auto dst_data = recv_x_int4 + (recv_token_begin_idx + i) * hidden_int4;
            UNROLLED_WARP_COPY_LL(7, lane_id, hidden_int4, dst_data, src_data, ld_nc_global, st_na_global);

            // Copy scales
            if constexpr(kUseQuant8Bit) {
                const auto src_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(src_data) + hidden_bytes);
                const auto num_elems_per_pack = static_cast<int>(sizeof(packed_t) / sizeof(scale_t));
                const auto token_idx = recv_token_begin_idx + i;
                const auto token_stride = num_elems_per_pack;
                const auto pack_stride = num_ranks * num_max_dispatch_tokens_per_rank * num_elems_per_pack;

                if constexpr(kQuantGroupSize == 0) {
                    if (lane_id == 0) {
                        recv_x_scales[token_idx] = ld_nc_global(src_scales);
                    }
                } else {
                    if (lane_id < kNumScales) {
                        const auto pack_idx = lane_id / num_elems_per_pack;
                        const auto elem_idx = lane_id % num_elems_per_pack;
                        auto scale = extract_required_scale_format<kUseUE8M0>(ld_nc_global(src_scales + lane_id));
                        recv_x_scales[token_idx * token_stride + pack_idx * pack_stride + elem_idx] = scale;
                    }
                    if (lane_id + kWarpSize < kNumScales) {
                        const auto pack_idx = (lane_id + kWarpSize) / num_elems_per_pack;
                        const auto elem_idx = (lane_id + kWarpSize) % num_elems_per_pack;
                        auto scale = extract_required_scale_format<kUseUE8M0>(ld_nc_global(src_scales + lane_id + kWarpSize));
                        recv_x_scales[token_idx * token_stride + pack_idx * pack_stride + elem_idx] = scale;
                    }
                }
            }
        }
    }
}

void dispatch(void* packed_recv_x, void* packed_recv_x_scales,
              void* packed_recv_src_info, int64_t* packed_recv_layout_range,
              int* packed_recv_count,
              int* global_atomic_counter,
              void* rdma_recv_x, int64_t* rdma_recv_count, void* rdma_x,
              const void* x, const int64_t* topk_idx,
              int64_t* next_clean, int num_next_clean_int,
              int num_tokens, int hidden, int num_max_dispatch_tokens_per_rank,
              int num_topk, int num_experts, int rank, int num_ranks,
              int quant_type, int quant_group_size, bool fp8_round_scale,
              bool pack_src_info,
              void* workspace, int num_device_sms,
              hipStream_t stream, int phases) {
    constexpr int kMaxNumWarps = 16;
    constexpr int kMinSms = 48;
    constexpr int kMaxSms = 80;
    constexpr int kNumMaxTopK = 16;
    EP_HOST_ASSERT(num_topk <= kNumMaxTopK);
    const auto ll_cfg = get_low_latency_launch_config(
        num_experts, num_device_sms, kMinSms, kMaxSms, num_topk, kMaxNumWarps);
    const auto num_warp_groups = ll_cfg.num_warp_groups;
    const auto num_warps_per_group = ll_cfg.num_warps_per_group;
    const auto num_warps = ll_cfg.num_warps;
    const auto num_sms = ll_cfg.num_sms;
    // Workspace checks
    auto atomic_counter_per_expert = reinterpret_cast<int*>(workspace);
    auto atomic_finish_counter_per_expert = atomic_counter_per_expert + num_experts;
    EP_HOST_ASSERT(num_experts * sizeof(int) * 2 <= NUM_WORKSPACE_BYTES);

    EP_HOST_ASSERT(quant_group_size == 0 || quant_group_size == 128);

    int magic = call_nums;
    #ifdef DEEPEP_DEVICE_DEBUG
    if (magic > 0) {
        printf("rank %d ori dispatch launch config num_sms %d num_warps %d, num_tokens %d (num_max_dispatch_tokens_per_rank %d) num_experts %d num_ranks %d num_topk %d hidden %d magic %d\n",
            rank, num_sms, num_warps, num_tokens, num_max_dispatch_tokens_per_rank, num_experts, num_ranks, num_topk, hidden, magic);
            fflush(stdout);
    }
    #endif


#define DISPATCH_LAUNCH_CASE(hidden)                                                \
  {                                                                                 \
    auto dispatch_func = dispatch<hidden, 0, 0, kMaxNumWarps>;                      \
    if (quant_group_size == 0) {                                                    \
        switch (quant_type) {                                                       \
            case 1: dispatch_func = dispatch<hidden, 1, 0, kMaxNumWarps>; break;    \
            case 2: dispatch_func = dispatch<hidden, 2, 0, kMaxNumWarps>; break;    \
            case 3: dispatch_func = dispatch<hidden, 3, 0, kMaxNumWarps>; break;    \
            case 4: dispatch_func = dispatch<hidden, 4, 0, kMaxNumWarps>; break;    \
        }                                                                           \
    } else {                                                                        \
        switch (quant_type) {                                                       \
            case 1: dispatch_func = dispatch<hidden, 1, 128, kMaxNumWarps>; break;  \
            case 2: dispatch_func = dispatch<hidden, 2, 128, kMaxNumWarps>; break;  \
            case 3: dispatch_func = dispatch<hidden, 3, 128, kMaxNumWarps>; break;  \
            case 4: dispatch_func = dispatch<hidden, 4, 128, kMaxNumWarps>; break;  \
        }                                                                           \
    }                                                                               \
    LAUNCH_KERNEL_NON_COOPERATIVE(&cfg, dispatch_func,                              \
        packed_recv_x, packed_recv_x_scales,                                        \
        packed_recv_src_info, packed_recv_layout_range, packed_recv_count,          \
        global_atomic_counter,                                                      \
        rdma_recv_x, rdma_recv_count, rdma_x, x, topk_idx,                          \
        atomic_counter_per_expert, atomic_finish_counter_per_expert,                \
        next_clean, num_next_clean_int,                                             \
        num_tokens, num_max_dispatch_tokens_per_rank,                               \
        num_topk, num_experts, rank, num_ranks,                                     \
        num_warp_groups, num_warps_per_group, fp8_round_scale, pack_src_info, phases);             \
  }                                                                                 \
  break

    SETUP_LAUNCH_CONFIG(num_sms, num_warps * kWarpSize, stream);
    SWITCH_HIDDEN(DISPATCH_LAUNCH_CASE);
#undef DISPATCH_LAUNCH_CASE
}

template <bool kUseLogFMT, int kHidden, int kNumMaxTopk, int kMaxNumWarps=16>
__global__ __launch_bounds__(16 * kWarpSize, 1) void
combine(void* combined_x,
        void* rdma_recv_x, int64_t* rdma_recv_flag, void* rdma_send_x,
        const void* x, const int64_t* topk_idx, const float* topk_weights,
        const int* src_info, const int64_t* layout_range,
        int* global_atomic_counter,
        int64_t* combine_wait_recv_cost_stats,
        int64_t* next_clean, int num_next_clean_int,
        int* atomic_clean_flag,
        int num_combined_tokens, int hidden, int num_topk,
        int num_max_dispatch_tokens_per_rank,
        int num_experts, int rank, int num_ranks,
        int num_warp_groups, int num_warps_per_group,
        int phases, bool zero_copy) {
    const auto sm_id = static_cast<int>(blockIdx.x);
    const auto num_sms = static_cast<int>(gridDim.x);
    const auto thread_id = static_cast<int>(threadIdx.x);
    const auto num_threads = static_cast<int>(blockDim.x);
    const auto warp_id = thread_id / kWarpSize, lane_id = get_lane_id();
    const auto num_local_experts = num_experts / num_ranks;
    const auto warp_group_id = warp_id / num_warps_per_group;
    const auto sub_warp_id = warp_id % num_warps_per_group;
    const auto num_warps = num_threads / kWarpSize;
    const auto responsible_expert_idx = sm_id * num_warp_groups + warp_group_id;

    // Data type staffs
    constexpr int kNumElemsPerInt4 = sizeof(int4) / sizeof(hip_bfloat16);
    const size_t hidden_bf16_int4 = kHidden / kNumElemsPerInt4;

    // Message package
    EP_STATIC_ASSERT(kHidden % QUANTIZATION_GROUPSIZE == 0, "Invalid hidden");

    constexpr int bSupportLogFMT = kUseLogFMT && hidden_bf16_int4 % (kWarpSize * 2) == 0;
    constexpr int kNumSendUnrolls = bSupportLogFMT ? 2 : 1;
    constexpr int kNumRecvUnrolls = bSupportLogFMT ? 2 : 1;
    constexpr int kNumMsgInt4ElemPerWarp = kWarpSize * kNumSendUnrolls;
    EP_STATIC_ASSERT(hidden_bf16_int4 % (kNumSendUnrolls * kWarpSize) == 0, "Invalid hidden");
    EP_STATIC_ASSERT(kNumSendUnrolls >= kNumRecvUnrolls, "Invalid unroll factors");

    constexpr int kNumDivisions = kHidden / QUANTIZATION_GROUPSIZE;
    constexpr int kNumMetaBytes = kNumDivisions * sizeof(__hip_bfloat162);
    constexpr int kNumSendLogFMTBytes = kNumMsgInt4ElemPerWarp * sizeof(int4);
    constexpr int kNumStages = 3;
    constexpr int kLogFMTShmemSize =
        bSupportLogFMT ? kMaxNumWarps * (kNumStages * kNumSendLogFMTBytes + kNumMetaBytes) : 1;
    __shared__ uint8_t smem_buffer[kLogFMTShmemSize];
    /////////////////////////////////////////////

    constexpr size_t num_bytes_per_slot = kHidden * sizeof(hip_bfloat16) + kNumMetaBytes;
    EP_STATIC_ASSERT(num_bytes_per_slot % sizeof(int4) == 0, "Invalid vectorization");

    __shared__ volatile int sync_large_warp_counters[kMaxNumWarps];
    if (threadIdx.x==0){
        #pragma unroll
        for (int i = 0; i < kMaxNumWarps; ++i) {
            sync_large_warp_counters[i] = 0;
        }
    }
    __syncthreads();

    // Sending phase
    if ((phases & LOW_LATENCY_SEND_PHASE) == 0)
        goto LOW_LATENCY_COMBINE_RECV;

    // Clean up next buffer
    if (sm_id == 0 and warp_group_id == 0 and sub_warp_id == 0) {
        #pragma unroll
        for (int i = lane_id; i < num_next_clean_int; i += kWarpSize)
            next_clean[i] = 0;

        // Notify before executing `int_p`
        syncwarp();
        if (lane_id == 0)
            atomic_add_release_global(atomic_clean_flag, num_experts);
    }

    // Issue IBGDA sends
    if (responsible_expert_idx < num_experts) {
        const auto dst_rank = responsible_expert_idx / num_local_experts;
        const auto local_expert_idx = responsible_expert_idx % num_local_experts;
        const auto global_expert_idx = rank * num_local_experts + local_expert_idx;
        const auto layout = __ldg(layout_range + local_expert_idx * num_ranks + dst_rank);
        const auto local_x = reinterpret_cast<const int4*>(x) +
                             local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank * hidden_bf16_int4;
        const auto local_src_info = src_info + local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank;
        const auto rdma_send_x_vec = reinterpret_cast<uint8_t*>(rdma_send_x) +
                                     local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank * num_bytes_per_slot;
        auto smem_ptr = smem_buffer + warp_id * (kNumStages * kNumSendLogFMTBytes + kNumMetaBytes);
        auto logfmt_buffers = PatternVisitor([=](const int& i) { return reinterpret_cast<int4*>(smem_ptr + i * kNumSendLogFMTBytes); });
        auto meta_buffers = bSupportLogFMT ? reinterpret_cast<__hip_bfloat162*>(smem_ptr + kNumStages * kNumSendLogFMTBytes) : nullptr;
        auto get_num_logfmt_bytes = [&](const int& offset_int4) {
            return min(kNumSendLogFMTBytes, static_cast<int>((hidden_bf16_int4 - offset_int4) * sizeof(int4)));
        };
        auto logfmt_load_global2lds = [&](const int& stage_idx, const int4* gmem_ptr, const int& num_bytes) {
            UNROLLED_WARP_COPY_LL(1, lane_id, num_bytes / sizeof(int4),
                reinterpret_cast<int4 *>(logfmt_buffers[stage_idx]),
                reinterpret_cast<const int4 *>(gmem_ptr),
                ld_direct_global, st_na_global);
        };

        // Unpack layout
        int offset, num_tokens_to_send;
        unpack2(layout, num_tokens_to_send, offset);

        // Issue IBGDA send
        for (int token_idx = offset + sub_warp_id; token_idx < offset + num_tokens_to_send; token_idx += num_warps_per_group) {
            const auto x_int4 = local_x + token_idx * hidden_bf16_int4;
            const auto rdma_send_type_row = reinterpret_cast<int*>(rdma_send_x_vec + token_idx * num_bytes_per_slot);
            const auto rdma_send_x_vec_row = reinterpret_cast<uint8_t*>(rdma_send_type_row);

            // Copy directly to local rank, or copy to buffer and issue RDMA
            const auto src_idx = __ldg(local_src_info + token_idx);
            const auto buf_ptr = reinterpret_cast<int64_t>(rdma_send_x_vec_row);
            const auto dst_ptr = reinterpret_cast<uint64_t>(rdma_recv_x) + (global_expert_idx * num_max_dispatch_tokens_per_rank + src_idx) * num_bytes_per_slot;

            uint64_t dst_p2p_ptr = internode::shmem_get_p2p_ptr((void*)dst_ptr, rank, dst_rank);
            int num_send_bytes = hidden * sizeof(hip_bfloat16);

            if (not zero_copy or dst_p2p_ptr != 0) {
                const auto cpy_src_int4_ptr = zero_copy ? reinterpret_cast<int4*>(buf_ptr) : x_int4;
                const auto cpy_dst_int4_ptr = dst_p2p_ptr == 0 ? reinterpret_cast<int4*>(buf_ptr) : reinterpret_cast<int4*>(dst_p2p_ptr);

                constexpr int kNumIters = hidden_bf16_int4 / kNumMsgInt4ElemPerWarp;
                EP_STATIC_ASSERT(kNumIters >= 1, "hidden length too small");

                if constexpr (bSupportLogFMT) {
                    int logfmt_offset_bytes = kNumMetaBytes;
                    constexpr int kNumInt4PerDivision = 128 / kNumElemsPerInt4;
                    int encoded_bytes[kNumStages];

                    logfmt_load_global2lds(0, cpy_src_int4_ptr, get_num_logfmt_bytes(0));
                    syncwarp();

                    if (kNumStages > 2 && kNumIters > 1) {
                        int warp_offset = /*1 * */kNumMsgInt4ElemPerWarp;
                        logfmt_load_global2lds(1, cpy_src_int4_ptr + warp_offset, get_num_logfmt_bytes(warp_offset));

                        int thread_offset = /*0 + */lane_id * kNumSendUnrolls;
                        int num_bytes = logfmt_encode<kNumSendUnrolls>(
                            logfmt_buffers[0],
                            (thread_offset % kNumInt4PerDivision == 0) ? meta_buffers + thread_offset / kNumInt4PerDivision : nullptr,
                            lane_id
                        );
                        encoded_bytes[0] = num_bytes;
                    }
                    syncwarp();

                    for (int iter_idx = 0; iter_idx < kNumIters; ++iter_idx) {
                        const int stage_last_iter = iter_idx + kNumStages - 1;
                        if (stage_last_iter < kNumIters) {
                            int stage_idx = stage_last_iter % kNumStages;
                            int warp_offset = stage_last_iter * kNumMsgInt4ElemPerWarp;
                            logfmt_load_global2lds(stage_idx, cpy_src_int4_ptr + warp_offset, get_num_logfmt_bytes(warp_offset));
                        }

                        const int stage_next_iter = iter_idx + 1;
                        if (stage_next_iter < kNumIters) {
                            int stage_idx = stage_next_iter % kNumStages;
                            int warp_offset = stage_next_iter * kNumMsgInt4ElemPerWarp;
                            int thread_offset = warp_offset + lane_id * kNumSendUnrolls;
                            int num_bytes = logfmt_encode<kNumSendUnrolls>(
                                logfmt_buffers[stage_idx],
                                (thread_offset % kNumInt4PerDivision == 0) ? meta_buffers + thread_offset / kNumInt4PerDivision : nullptr,
                                lane_id
                            );
                            encoded_bytes[stage_idx] = num_bytes;
                        }

                        if (iter_idx < kNumIters) {
                            int stage_idx = iter_idx % kNumStages;
                            using vec_type = uint64_t;
                            int nvecs = encoded_bytes[stage_idx] / sizeof(vec_type);
                            if (nvecs > 0) {
                                UNROLLED_WARP_COPY_LL(1, lane_id, nvecs,
                                    reinterpret_cast<vec_type*>(reinterpret_cast<uint8_t*>(cpy_dst_int4_ptr) + logfmt_offset_bytes),
                                    reinterpret_cast<vec_type*>(logfmt_buffers[stage_idx]),
                                    ld_direct_global, st_na_global);
                            }
                            logfmt_offset_bytes += encoded_bytes[stage_idx];
                        }

                        syncwarp();
                    }

                    num_send_bytes = logfmt_offset_bytes;

                    // Store metadata
                    using meta_vec_type = uint32_t;
                    UNROLLED_WARP_COPY_LL(1, lane_id, kNumMetaBytes / sizeof(meta_vec_type),
                        reinterpret_cast<meta_vec_type*>(cpy_dst_int4_ptr),
                        reinterpret_cast<meta_vec_type*>(meta_buffers),
                        ld_direct_global, st_na_global);

                } else {
                    for (int iter_idx = 0; iter_idx < kNumIters; ++iter_idx) {
                        int warp_offset = iter_idx * kNumMsgInt4ElemPerWarp;
                        UNROLLED_WARP_COPY_LL(kNumSendUnrolls, lane_id, kNumMsgInt4ElemPerWarp,
                            cpy_dst_int4_ptr + warp_offset,
                            cpy_src_int4_ptr + warp_offset,
                            ld_direct_global, st_na_global);
                        syncwarp();
                    }
                    num_send_bytes = hidden_bf16_int4 * sizeof(int4);
                }

                syncwarp();
            }

            if (dst_p2p_ptr == 0) {
                internode_ll_putmem_nbi((void*)dst_ptr, (void*)buf_ptr,
                                        num_ranks, dst_rank, local_expert_idx,
                                        num_send_bytes);
            }
        }

        // Put finishing flag
        // EP_DEVICE_ASSERT(num_warps_per_group > 1);
        if (lane_id == 0){
            volatile int ret = __hip_atomic_fetch_add(&sync_large_warp_counters[warp_group_id], 1,__ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
        }
        syncwarp();
        while (sync_large_warp_counters[warp_group_id] < num_warps_per_group);

        if (sub_warp_id == 0 and lane_id == 0) {
            while (ld_acquire_global(atomic_clean_flag) == 0);

            auto dst_ptr = rdma_recv_flag + global_expert_idx;
            uint64_t p2p_ptr = internode::shmem_get_p2p_ptr((void*)dst_ptr, rank, dst_rank);
            if (p2p_ptr == 0) {  // RDMA
                internode_ll_long_atomic_add(dst_ptr, 1, num_ranks, dst_rank, local_expert_idx);
            } else {
                st_na_release(reinterpret_cast<int *>(p2p_ptr), 1);
            }

            atomic_add_release_global(atomic_clean_flag, -1);
        }
        syncwarp();
    }

    // Receiving phase
LOW_LATENCY_COMBINE_RECV:
    if ((phases & LOW_LATENCY_RECV_PHASE) == 0)
        return;

    // Wait all ranks to arrive and notify PCIe usage
    if (responsible_expert_idx < num_experts) {
        // EP_DEVICE_ASSERT(num_warps_per_group > 1);
        if (sub_warp_id == 0 and lane_id == 0) {
            const auto src_rank = responsible_expert_idx / num_local_experts;
            auto start_time = wall_clock64();
            uint64_t wait_recv_cost = 0;
            while (ld_acquire_global(reinterpret_cast<int*>(rdma_recv_flag + responsible_expert_idx)) == 0  // recv not ready
                   && (wait_recv_cost = wall_clock64() - start_time) <= NUM_TIMEOUT_CYCLES   // not timeout
            );

            // Mask rank if timeout
            if (wait_recv_cost > NUM_TIMEOUT_CYCLES) {
                printf("Warning: DeepEP timeout for combine receive, rank %d, local_expert_idx %d, src_rank %d\n",
                       rank, responsible_expert_idx % num_local_experts, src_rank);
            }

            if (combine_wait_recv_cost_stats != nullptr) {
                atomicAdd(reinterpret_cast<unsigned long long*>(combine_wait_recv_cost_stats + src_rank), wait_recv_cost);
            }
        }
    }
    grid_barrier(global_atomic_counter, num_sms);

    // Reduce tokens with FP8 cast
    // EP_DEVICE_ASSERT(num_topk <= kWarpSize and hidden_bf16_int4 <= num_threads);
    EP_STATIC_ASSERT(kHidden % (kWarpSize * kNumElemsPerInt4) == 0, "Invalid vectorization");

    constexpr int num_decode_warps = hidden_bf16_int4 / (kNumRecvUnrolls * kWarpSize);

    constexpr int kNumDivisionBytes = kNumDivisions * sizeof(float);
    constexpr int kNumBF16PerWarpBytes = kWarpSize * kNumRecvUnrolls * sizeof(int4);
    constexpr int kNumLogFMTPerWarpBytes = kNumBF16PerWarpBytes * 10 / 16;

    auto log_amax_buffers =
        PatternVisitor([=](const int& i) { return reinterpret_cast<float*>(smem_buffer + i * kNumDivisionBytes); });
    auto log_amin_buffers = PatternVisitor([=](const int& i) {
      return reinterpret_cast<float*>(smem_buffer + kNumStages * kNumDivisionBytes + i * kNumDivisionBytes);
    });
    auto cast_info_buffers = PatternVisitor([=](const int& i) {
      return reinterpret_cast<int*>(smem_buffer + kNumStages * kNumDivisionBytes * 2 + i * kNumDivisionBytes);
    });

    int topk_idx_by_lane = -1;
    float topk_weights_by_lane = -1;
    int stage_idx = 0;
    for (int token_idx = sm_id; token_idx < num_combined_tokens; token_idx += num_sms) {
        if (lane_id < num_topk) {
            topk_idx_by_lane = static_cast<int>(__ldg(topk_idx + token_idx * num_topk + lane_id));
            topk_weights_by_lane = __ldg(topk_weights + token_idx * num_topk + lane_id);
        }

        for (int w_i = warp_id; w_i < num_decode_warps; w_i += num_warps) {
            float combined_values[kNumElemsPerInt4 * kNumRecvUnrolls] = {0.0f};
            #pragma unroll
            for (int i = 0; i < num_topk; ++ i) {
                int topk_idx_reg = shfl_sync(topk_idx_by_lane, i);
                if (topk_idx_reg < 0)
                    continue;
                const auto& topk_weight_reg = shfl_sync(topk_weights_by_lane, i);

                // Read from sources
                auto rdma_buffer_type = reinterpret_cast<const uint8_t*>(reinterpret_cast<uint8_t*>(rdma_recv_x) +
                    (topk_idx_reg * num_max_dispatch_tokens_per_rank + token_idx) * num_bytes_per_slot);

                if constexpr(bSupportLogFMT) {
                    const uint8_t* data_buffer = rdma_buffer_type + kNumMetaBytes;

                    if(w_i == 0) {
                        logfmt_check_amaxmin<kNumDivisions / (kWarpSize / 16), kNumSendUnrolls, kNumRecvUnrolls>(
                            /*meta_buffer*/rdma_buffer_type,
                            reinterpret_cast<int4*>(log_amax_buffers[stage_idx]),
                            reinterpret_cast<int4*>(log_amin_buffers[stage_idx]),
                            cast_info_buffers[stage_idx],
                            lane_id);
                    }

                    __syncthreads();

                    const auto& info = cast_info_buffers[stage_idx][w_i];
                    bool enable_cast = info & 1;
                    int num_casted_prefix = info >> 1;

                    int warp_offset = kNumLogFMTPerWarpBytes * num_casted_prefix +
                                      kNumBF16PerWarpBytes * (w_i - num_casted_prefix);
                    int lane_offset = (enable_cast ? kNumLogFMTPerWarpBytes : kNumBF16PerWarpBytes) / kWarpSize * lane_id;

                    const uint8_t* thread_data_ptr = data_buffer + warp_offset + lane_offset;

                    int log_amaxmin_per_warp = kNumRecvUnrolls * kWarpSize * sizeof(int4) / sizeof(hip_bfloat16) / QUANTIZATION_GROUPSIZE;
                    int division_idx = w_i * log_amaxmin_per_warp + lane_id * log_amaxmin_per_warp / kWarpSize;

                    decode_and_accumulate<kNumRecvUnrolls>(
                        reinterpret_cast<const uint32_t*>(thread_data_ptr),
                        combined_values,
                        log_amax_buffers[stage_idx][division_idx],
                        log_amin_buffers[stage_idx][division_idx],
                        enable_cast,
                        topk_weight_reg);
                } else {
                    const uint8_t* data_buffer = rdma_buffer_type;

                    int warp_offset = kNumBF16PerWarpBytes * w_i;
                    int lane_offset = kNumBF16PerWarpBytes / kWarpSize * lane_id;
                    const uint8_t* thread_data_ptr = data_buffer + warp_offset + lane_offset;

                    #pragma unroll
                    for (int j = 0; j < kNumRecvUnrolls; ++j) {
                        auto tmp_rdma_value = ld_nc_global(reinterpret_cast<const int4*>(thread_data_ptr) + j);
                        const auto x_bf16 = reinterpret_cast<const hip_bfloat16*>(&tmp_rdma_value);

                        #pragma unroll
                        for (int k = 0; k < kNumElemsPerInt4; ++k) {
                            int combined_idx = j * kNumElemsPerInt4 + k;
                            combined_values[combined_idx] += static_cast<float>(x_bf16[k]) * topk_weight_reg;
                        }
                    }
                }
            }

            int4 combined_int4[kNumRecvUnrolls];
            auto combined_bf16 = reinterpret_cast<hip_bfloat16 *>(&combined_int4[0]);
            #pragma unroll
            for (int j = 0; j < kNumElemsPerInt4 * kNumRecvUnrolls; ++ j) {
                combined_bf16[j] = static_cast<hip_bfloat16>(combined_values[j]);
            }

            for(int j = 0; j < kNumRecvUnrolls; ++ j) {
                (reinterpret_cast<int4*>(combined_x) + token_idx * hidden_bf16_int4 +
                w_i * kWarpSize * kNumRecvUnrolls)[lane_id * kNumRecvUnrolls + j] = combined_int4[j];
            }
        }
    }
}

void combine(void* combined_x,
             void* rdma_recv_x, int64_t* rdma_recv_flag, void* rdma_send_x,
             const void* x, const int64_t* topk_idx, const float* topk_weights,
             const int* src_info, const int64_t* layout_range,
             int* global_atomic_counter,
             int64_t* combine_wait_recv_cost_stats,
             int64_t* next_clean, int num_next_clean_int,
             int num_combined_tokens, int hidden, int num_max_dispatch_tokens_per_rank,
             int num_topk, int num_experts, int rank, int num_ranks,
             bool use_logfmt,
             void* workspace, int num_device_sms, hipStream_t stream,
             int phases, bool zero_copy) {
    // Keep LogFMT on 8 warps; the non-LogFMT path does not use its LDS staging
    // and can use 16 warps for larger expert layouts.
    constexpr int kMaxNumWarpsLogFMT = 8;
    constexpr int kMaxNumWarpsNoLogFMT = 16;
    constexpr int kMinSms = 48;
    constexpr int kMaxSms = 80;
    constexpr int kMinNumWarps = 1;
    constexpr int kNumMaxTopk = 16;
    const int max_num_warps = use_logfmt ? kMaxNumWarpsLogFMT : kMaxNumWarpsNoLogFMT;
    const auto ll_cfg = get_low_latency_launch_config(
        num_experts, num_device_sms, kMinSms, kMaxSms, kMinNumWarps, max_num_warps);
    const auto num_warp_groups = ll_cfg.num_warp_groups;
    const auto num_warps_per_group = ll_cfg.num_warps_per_group;
    const int num_recv_per_sm = ceil_div(num_combined_tokens, num_device_sms);
    EP_HOST_ASSERT(num_warp_groups > 0 and num_warps_per_group > 0 and num_recv_per_sm >= 0);

    const auto num_warps = ll_cfg.num_warps;
    const auto num_sms =
        max(ll_cfg.num_sms, num_recv_per_sm == 0 ? 1 : ceil_div(num_combined_tokens, num_recv_per_sm));

    // Check workspace
    auto atomic_clean_flag = reinterpret_cast<int*>(workspace);
    EP_HOST_ASSERT(sizeof(int) <= NUM_WORKSPACE_BYTES);
    EP_HOST_ASSERT(num_topk <= kNumMaxTopk);

    int magic = call_nums;
    #ifdef DEEPEP_DEVICE_DEBUG
    call_nums++;
    if (magic > 0) {
        printf("rank %d ori combine launch config num_sms %d num_warps %d, num_tokens %d (num_max_dispatch_tokens_per_rank %d) num_experts %d num_ranks %d num_topk %d hidden %d magic %d\n",
            rank, num_sms, num_warps, num_combined_tokens, num_max_dispatch_tokens_per_rank, num_experts, num_ranks, num_topk, hidden, magic);
            fflush(stdout);
    }
    #endif

#define COMBINE_LAUNCH_CASE(hidden)                                            \
  {                                                                            \
    auto combine_func = use_logfmt ?                                           \
         combine<true, hidden, kNumMaxTopk, kMaxNumWarpsLogFMT> :              \
         combine<false, hidden, kNumMaxTopk, kMaxNumWarpsNoLogFMT>;             \
    LAUNCH_KERNEL_NON_COOPERATIVE(&cfg, combine_func,                          \
        combined_x, rdma_recv_x, rdma_recv_flag, rdma_send_x,                  \
        x, topk_idx, topk_weights, src_info, layout_range,                     \
        global_atomic_counter, combine_wait_recv_cost_stats,                   \
        next_clean, num_next_clean_int,                                        \
        atomic_clean_flag, num_combined_tokens, hidden,                        \
        num_topk, num_max_dispatch_tokens_per_rank,                            \
        num_experts, rank, num_ranks,                                          \
        num_warp_groups, num_warps_per_group, phases, zero_copy);              \
  }                                                                            \
  break

    SETUP_LAUNCH_CONFIG(num_sms, num_warps * kWarpSize, stream);
    SWITCH_HIDDEN(COMBINE_LAUNCH_CASE);
#undef COMBINE_LAUNCH_CASE
}

template <int kHidden, int kNumMaxTopk, int kMaxNumWarps=16>
__global__ __launch_bounds__(16 * kWarpSize, 1) void
combine_sbo(bool disable_ll_layered,
        void* combined_x,
        void* rdma_recv_x, int64_t* rdma_recv_flag, void* rdma_send_x,
        const void* x, const int64_t* topk_idx, const float* topk_weights,
        const int64_t* src_info, const int64_t* layout_range,
        // Overlap specific parameters
        int* packed_recv_count, int* comp_signal, int block_m, int threshold,
        int* global_atomic_counter,
        int64_t* combine_wait_recv_cost_stats,
        int64_t* next_clean, int num_next_clean_int,
        int* atomic_clean_flag, int* atomic_finish_counter_per_expert,
        int num_combined_tokens, int hidden, int num_topk,
        int num_max_dispatch_tokens_per_rank,
        int num_experts, int rank, int num_ranks,
        int num_warp_groups, int num_warps_per_group,
        int phases, bool zero_copy) {
    const auto sm_id = static_cast<int>(blockIdx.x);
    const auto num_sms = static_cast<int>(gridDim.x);
    const auto thread_id = static_cast<int>(threadIdx.x);
    const auto num_threads = static_cast<int>(blockDim.x);
    const auto warp_id = thread_id / kWarpSize, lane_id = get_lane_id();
    const auto num_local_experts = num_experts / num_ranks;    // 16
    const auto warp_group_id = warp_id / num_warps_per_group;  // 0 0 0 ...  0
    const auto sub_warp_id = warp_id % num_warps_per_group;    // 0 1 2 ...  15
    const auto responsible_expert_idx = sm_id * num_warp_groups + warp_group_id;

    int* next_clean_data_ready_counter = reinterpret_cast<int*>(next_clean + num_experts);
    const auto num_nvl_ranks = NUM_MAX_NVL_PEERS;
    const auto num_nodes = num_ranks / num_nvl_ranks;

    constexpr int kNumElemsPerInt4 = sizeof(int4) / sizeof(hip_bfloat16);
    const size_t hidden_bf16_int4 = kHidden / kNumElemsPerInt4;

    // Message package
    EP_STATIC_ASSERT(kHidden % QUANTIZATION_GROUPSIZE == 0, "Invalid hidden");
    constexpr size_t num_bytes_per_slot = kHidden * sizeof(hip_bfloat16);
    EP_STATIC_ASSERT(num_bytes_per_slot % sizeof(int4) == 0, "Invalid vectorization");

    // Shared between warps in sms for overlap mode, where each sm only has one warp group
    __shared__ volatile int shared_vaild_signal_prefix_sum[40];

    // Sending phase
    if ((phases & LOW_LATENCY_SEND_PHASE) == 0)
        goto LOW_LATENCY_COMBINE_RECV;

    if (!disable_ll_layered and sm_id == num_sms - 1) {
        #pragma unroll
        for (int i = thread_id; i < num_experts; i += num_threads)
            next_clean[i] = 0;

        // clean data ready flag
        for (int i = thread_id; i < num_max_dispatch_tokens_per_rank * num_ranks; i += num_threads) {
            int token_idx = i / num_ranks;
            int rank_id = i % num_ranks;
            {
                auto node_id = rank_id / num_nvl_ranks;
                auto nvl_rank_id = rank_id % num_nvl_ranks;
                auto* data_ready_flag_ptr = reinterpret_cast<int*>(next_clean_data_ready_counter) +
                    node_id * num_max_dispatch_tokens_per_rank * num_nvl_ranks + token_idx * num_nvl_ranks + rank % num_nvl_ranks;
                EP_DEVICE_ASSERT(data_ready_flag_ptr - next_clean_data_ready_counter <
                                 num_max_dispatch_tokens_per_rank * num_nodes * num_nvl_ranks * sizeof(int));
                const auto data_ready_p2p_src_ptr =
                    internode::shmem_get_p2p_ptr((void*)(data_ready_flag_ptr), rank, rank / num_nvl_ranks * num_nvl_ranks + nvl_rank_id);
                reinterpret_cast<int*>(data_ready_p2p_src_ptr)[0] = 0;
            }
        }
        // Notify before executing `int_p`
        __syncthreads();
        if (thread_id == 0)
            atomic_add_release_global(atomic_clean_flag, num_experts);
    }

    if (disable_ll_layered) {
        // Clean up next buffer
        if (sm_id == 0 and warp_group_id == 0 and sub_warp_id == 0) {
            #pragma unroll
            for (int i = lane_id; i < num_next_clean_int; i += kWarpSize)
                next_clean[i] = 0;

            // Notify before executing `int_p`
            syncwarp();
            if (lane_id == 0)
                atomic_add_release_global(atomic_clean_flag, num_experts);
        }
    }

    __syncthreads();

    // ========================================
    __shared__ int shared_vaild_signal_sum, shared_local_expert_idx;

    if (sub_warp_id == 0 and lane_id == 0) {
        shared_vaild_signal_prefix_sum[0] = (packed_recv_count[0] == 0 ? 1 : ceil_div(packed_recv_count[0], block_m));
        shared_local_expert_idx = 0;

        for (int i = 1; i < num_local_experts; i++) {
            shared_vaild_signal_prefix_sum[i] =
                shared_vaild_signal_prefix_sum[i - 1] + (packed_recv_count[i] == 0 ? 1 : ceil_div(packed_recv_count[i], block_m));
        }

        shared_vaild_signal_sum = shared_vaild_signal_prefix_sum[num_local_experts - 1];
    }
    __syncthreads();

    for (int vaild_signal_idx = sm_id; vaild_signal_idx < shared_vaild_signal_sum; vaild_signal_idx += num_sms) {

        if (sub_warp_id == 0 and lane_id == 0) {
            while (vaild_signal_idx >= shared_vaild_signal_prefix_sum[shared_local_expert_idx])
                shared_local_expert_idx++;
        }
        __syncthreads();

        // ===========================================

        const auto local_expert_idx = shared_local_expert_idx;
        const auto global_expert_idx = rank * num_local_experts + local_expert_idx;
        const auto local_x = static_cast<const int4*>(x) +
                                local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank * hidden_bf16_int4;
        const auto local_src_info = src_info + local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank;
        const auto rdma_send_x_vec = static_cast<uint8_t*>(rdma_send_x) +
                                        local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank * num_bytes_per_slot;

        int num_tokens_per_expert, num_signal_per_expert, local_expert_signal_idx;
        const int* gemm_comp_signal;
        num_tokens_per_expert = packed_recv_count[local_expert_idx];
        num_signal_per_expert = ceil_div(num_ranks * num_max_dispatch_tokens_per_rank, block_m);
        local_expert_signal_idx =
            (local_expert_idx == 0) ? vaild_signal_idx : vaild_signal_idx - shared_vaild_signal_prefix_sum[local_expert_idx - 1];
        gemm_comp_signal = comp_signal + num_signal_per_expert * local_expert_idx + local_expert_signal_idx;

        if (sub_warp_id == 0 and lane_id == 0 and num_tokens_per_expert != 0) {
            while (ld_acquire_global(gemm_comp_signal) != threshold)
                ;
        }

        __syncthreads();

        auto token_start_idx = local_expert_signal_idx * block_m;
        auto token_end_idx = min((local_expert_signal_idx + 1) * block_m, num_tokens_per_expert);
        for (int token_idx = sub_warp_id + token_start_idx; token_idx < token_end_idx; token_idx += num_warps_per_group) {
            const auto x_int4 = local_x + token_idx * hidden_bf16_int4;
            const auto rdma_send_type_row = reinterpret_cast<int*>(rdma_send_x_vec + token_idx * num_bytes_per_slot);
            const auto rdma_send_x_vec_row = reinterpret_cast<uint8_t*>(rdma_send_type_row);

            const auto dst_rank = static_cast<int>(__ldg(local_src_info + token_idx) >> 32);
            const auto src_idx = static_cast<int>(__ldg(local_src_info + token_idx) & 0xffffffff);

            const auto buf_ptr = reinterpret_cast<int64_t>(rdma_send_x_vec_row);
            const auto dst_ptr = reinterpret_cast<uint64_t>(rdma_recv_x) + (global_expert_idx * num_max_dispatch_tokens_per_rank + src_idx) * num_bytes_per_slot;

            uint64_t p2p_ptr = internode::shmem_get_p2p_ptr((void*)dst_ptr, rank, dst_rank);
            if (p2p_ptr == 0) {  // RDMA
                const auto buf_int4_ptr = reinterpret_cast<int4*>(buf_ptr);
                if (not zero_copy){
                    UNROLLED_WARP_COPY_LL(7, lane_id, hidden_bf16_int4, buf_int4_ptr, x_int4, ld_nc_global, st_na_global);
                }

                internode_ll_putmem_nbi((void*)dst_ptr, (void*)buf_ptr,
                    num_ranks, dst_rank, local_expert_idx,
                    hidden * sizeof(hip_bfloat16));
            } else {
                // NOTES: only 2 load iterations for 7K hidden with 8 unrolls
                const auto* src_int4_ptr = reinterpret_cast<const int4*>(x_int4);
                const auto* dst_int4_ptr = reinterpret_cast<int4*>(p2p_ptr);
                UNROLLED_WARP_COPY_LL(7, lane_id, hidden_bf16_int4, dst_int4_ptr, src_int4_ptr, ld_nc_global, st_na_global);
            }
        }

        __syncthreads();

        bool put_finish_flag = false;
        if (sub_warp_id == 0) {  //
            if (lane_id == 0) {
                const auto finish_counter = (num_tokens_per_expert == 0 ? 1 : ceil_div(num_tokens_per_expert, block_m));
                if ((atomicAdd(atomic_finish_counter_per_expert + local_expert_idx, 1) + 1) == finish_counter)
                    put_finish_flag = true;
            }
            put_finish_flag = shfl_sync(put_finish_flag, 0);
        }

        __syncthreads();
        if (sub_warp_id == 0 and put_finish_flag) {
            for (int dst_rank = lane_id; dst_rank < num_ranks; dst_rank += 64) {

                while (ld_acquire_global(atomic_clean_flag) == 0);

                auto dst_ptr = rdma_recv_flag + global_expert_idx;
                uint64_t p2p_ptr = internode::shmem_get_p2p_ptr((void*)dst_ptr, rank, dst_rank);
                if (p2p_ptr == 0) {  // RDMA
                    internode_ll_long_atomic_add(dst_ptr, 1, num_ranks, dst_rank, local_expert_idx);
                } else {
                    st_na_release(reinterpret_cast<int *>(p2p_ptr), 1);
                }

                atomic_add_release_global(atomic_clean_flag, -1);
            }
            if (lane_id == 0)
                atomic_finish_counter_per_expert[local_expert_idx] = 0;
        }

        __syncthreads();
    }

// Receiving phase
LOW_LATENCY_COMBINE_RECV:
    if ((phases & LOW_LATENCY_RECV_PHASE) == 0)
        return;

    // Wait all ranks to arrive and notify PCIe usage
    if (responsible_expert_idx < num_experts) {
        // EP_DEVICE_ASSERT(num_warps_per_group > 1);
        if (sub_warp_id == 0 and lane_id == 0) {
            const auto src_rank = responsible_expert_idx / num_local_experts;
            auto start_time = wall_clock64();
            uint64_t wait_recv_cost = 0;
            while (ld_acquire_global(reinterpret_cast<int*>(rdma_recv_flag + responsible_expert_idx)) == 0  // recv not ready
                   && (wait_recv_cost = wall_clock64() - start_time) <= NUM_TIMEOUT_CYCLES   // not timeout
            );

            // Mask rank if timeout
            if (wait_recv_cost > NUM_TIMEOUT_CYCLES) {
                printf("Warning: DeepEP timeout for combine receive, rank %d, local_expert_idx %d, src_rank %d\n",
                       rank, responsible_expert_idx % num_local_experts, src_rank);
            }

            if (combine_wait_recv_cost_stats != nullptr) {
                atomicAdd(reinterpret_cast<unsigned long long*>(combine_wait_recv_cost_stats + src_rank), wait_recv_cost);
            }
        }
    }
    grid_barrier(global_atomic_counter, num_sms);

    // Reduce tokens with FP8 cast
    // EP_DEVICE_ASSERT(num_topk <= kWarpSize and hidden_bf16_int4 <= num_threads);
    EP_STATIC_ASSERT(kHidden % (kWarpSize * kNumElemsPerInt4) == 0, "Invalid vectorization");
    if (thread_id < hidden_bf16_int4) {
        for (int token_idx = sm_id; token_idx < num_combined_tokens; token_idx += num_sms) {
            // Read top-k indices and weights
            int reg_topk_idx[kNumMaxTopk];
            float reg_topk_weights[kNumMaxTopk];
            #pragma unroll
            for (int i = 0; i < num_topk; ++ i) {
                reg_topk_idx[i] = static_cast<int>(__ldg(topk_idx + token_idx * num_topk + i));
                reg_topk_weights[i] = __ldg(topk_weights + token_idx * num_topk + i);
            }

            float combined_values[kNumElemsPerInt4] = {0.0f};
            #pragma unroll
            for (int i = 0; i < num_topk; ++ i) if (reg_topk_idx[i] >= 0) {
                // Read from sources
                auto rdma_buffer_type = reinterpret_cast<const int*>(reinterpret_cast<uint8_t*>(rdma_recv_x) +
                    (reg_topk_idx[i] * num_max_dispatch_tokens_per_rank + token_idx) * num_bytes_per_slot);
                auto rdma_buffer_row = reinterpret_cast<const uint8_t*>(rdma_buffer_type);

                // Reduce
                auto x_vec = ld_nc_global(reinterpret_cast<const int4*>(rdma_buffer_row) + thread_id);
                const auto x_bf16 = reinterpret_cast<hip_bfloat16*>(&x_vec);
                #pragma unroll
                for (int j = 0; j < kNumElemsPerInt4; ++ j)
                    combined_values[j] += static_cast<float>(x_bf16[j]) * reg_topk_weights[i];
            }

            // Write results
            int4& combined_int4 = *reinterpret_cast<int4*>(combined_values);
            auto combined_bf16 = reinterpret_cast<hip_bfloat16*>(&combined_values);
            #pragma unroll
            for (int j = 0; j < kNumElemsPerInt4; ++ j)
                combined_bf16[j] = static_cast<hip_bfloat16>(combined_values[j]);
            (reinterpret_cast<int4*>(combined_x) + token_idx * hidden_bf16_int4)[thread_id] = combined_int4;
        }
    }
}

void combine_sbo(void* combined_x,
                 void* rdma_recv_x, int64_t* rdma_recv_flag, void* rdma_send_x,
                 const void* x, const int64_t* topk_idx, const float* topk_weights,
                 const int64_t* src_info, const int64_t* layout_range,
                 bool disable_ll_layered,
                 int* packed_recv_count, int* comp_signal,
                 int block_m, int threshold, int num_sms,
                 int* global_atomic_counter,
                 int64_t* combine_wait_recv_cost_stats,
                 int64_t* next_clean, int num_next_clean_int,
                 int num_combined_tokens, int hidden, int num_max_dispatch_tokens_per_rank,
                 int num_topk, int num_experts, int rank, int num_ranks,
                 void* workspace, int num_device_sms, hipStream_t stream,
                 int phases, bool zero_copy) {
    constexpr int kMaxNumWarps = 16;
    constexpr int kNumMaxTopk = 16;

    int num_warp_groups, num_warps_per_group, num_recv_per_sm, num_warps;

    if (phases == LOW_LATENCY_SEND_PHASE) {
        num_warp_groups = 1;
        num_warps_per_group = 16;
        num_recv_per_sm = ceil_div(num_combined_tokens, num_device_sms);
        EP_HOST_ASSERT(num_warp_groups > 0 and num_warps_per_group > 0 and num_recv_per_sm >= 0 and block_m > 0 and threshold > 0);

        num_warps = num_warp_groups * num_warps_per_group;
    } else {
        num_warp_groups = ceil_div(num_experts, num_device_sms);
        num_warps_per_group = kMaxNumWarps / num_warp_groups;
        num_recv_per_sm = ceil_div(num_combined_tokens, num_device_sms);
        EP_HOST_ASSERT(num_warp_groups > 0 and num_warps_per_group > 0 and num_recv_per_sm >= 0);

        num_warps = num_warp_groups * num_warps_per_group;
        num_sms = max(ceil_div(num_experts, num_warp_groups), num_recv_per_sm == 0 ? 1 : ceil_div(num_combined_tokens, num_recv_per_sm));
    }

    // Check workspace
    auto atomic_clean_flag = reinterpret_cast<int*>(workspace);
    auto atomic_finish_counter_per_expert = atomic_clean_flag + 1;
    EP_HOST_ASSERT(sizeof(int) <= NUM_WORKSPACE_BYTES);
    EP_HOST_ASSERT(num_topk <= kNumMaxTopk);

#define COMBINE_OVERLOP_LAUNCH_CASE(hidden)                                                     \
  {                                                                                             \
    auto combine_overlop_func = combine_sbo<hidden, kNumMaxTopk, kMaxNumWarps>;                 \
    LAUNCH_KERNEL_NON_COOPERATIVE(&cfg, combine_overlop_func,                                   \
        disable_ll_layered,                                                                     \
        combined_x, rdma_recv_x, rdma_recv_flag, rdma_send_x,                                   \
        x, topk_idx, topk_weights, src_info, layout_range,                                      \
        packed_recv_count, comp_signal, block_m, threshold,                                     \
        global_atomic_counter, combine_wait_recv_cost_stats,                                    \
        next_clean, num_next_clean_int,                                                         \
        atomic_clean_flag, atomic_finish_counter_per_expert,                                    \
        num_combined_tokens, hidden,                                                            \
        num_topk, num_max_dispatch_tokens_per_rank,                                             \
        num_experts, rank, num_ranks,                                                           \
        num_warp_groups, num_warps_per_group, phases, zero_copy);                               \
  }                                                                                             \
  break

    SETUP_LAUNCH_CONFIG(num_sms, num_warps * kWarpSize, stream);
    SWITCH_HIDDEN(COMBINE_OVERLOP_LAUNCH_CASE);
#undef COMBINE_OVERLOP_LAUNCH_CASE
}

template <int kHidden, int kQuantType=0, int kQuantGroupSize=0>
__global__ __launch_bounds__(1024, 1) void
dispatch_ll_layered_opt(void* packed_recv_x, void* packed_recv_x_scales,
         int64_t* packed_recv_src_info, float* packed_recv_weights_info, int64_t* packed_recv_layout_range,
         int* packed_recv_count,
         int* global_atomic_counter,
         int*  recv_token_unique_map,
         int*  recv_token_unique_counter,
         int64_t* recv_token_meta,
         void* rdma_recv_x, int64_t* rdma_recv_count, int64_t* rdma_node_recv_flag, void* rdma_x,
         const void* x, const int64_t* topk_idx, const float* topk_weights, uint32_t* node_topk_froward_rank_mask, int* node_tokens,
         int* atomic_counter_per_expert, int* atomic_finish_counter_per_expert,
         int64_t* next_clean, int num_next_clean_int, int64_t* next_clean_node_tokens, int num_next_clean_node_tokens, int magic,
         int num_tokens, int num_max_dispatch_tokens_per_rank,
         int num_topk, int num_experts, int rank, int num_ranks, volatile uint32_t* curr_xdp_reg,
         void** nvl_buffer_ptrs, int low_latency_buffer_idx, size_t signaling_buffer_bytes_aligned,
         size_t send_buffer_bytes, size_t send_buffer_stride, size_t recv_buffer_stride,
         int num_warp_groups, int num_warps_per_group, int grouped_sms,
         bool fp8_round_scale, int phases) {
    const auto sm_id = static_cast<int>(blockIdx.x);
    const auto thread_id = static_cast<int>(threadIdx.x);
    const auto warp_id = thread_id / kWarpSize, lane_id = get_lane_id();
    const auto num_sms = static_cast<int>(gridDim.x);
    const auto num_warps = num_warp_groups * num_warps_per_group;
    const auto num_local_experts = num_experts / num_ranks;
    const auto warp_group_id = warp_id / num_warps_per_group;
    const auto sub_warp_id = warp_id % num_warps_per_group;
    const auto responsible_expert_idx = sm_id * num_warp_groups + warp_group_id;
    const auto nodes_nums = num_ranks / 8;
    const auto local_node = rank / 8;
    const auto num_local_node_experts = num_experts / nodes_nums;
    __shared__ uint64_t nvl_buffer_ptrs_shared[2 * NUM_MAX_NVL_PEERS];
    if (thread_id < 2 * NUM_MAX_NVL_PEERS)
        nvl_buffer_ptrs_shared[thread_id] = reinterpret_cast<uint64_t>(nvl_buffer_ptrs[thread_id]);
    // __syncthreads();

    constexpr bool kUseQuant8Bit = kQuantType > 0;
    constexpr bool kUseUE8M0 = kQuantType == 3;
    using scale_t = std::conditional_t<kUseUE8M0, uint8_t, float>;
    using packed_t = std::conditional_t<kUseUE8M0, uint32_t, float>;
    EP_STATIC_ASSERT(sizeof(packed_t) % sizeof(scale_t) == 0, "Invalid vector length");

    // Quantization staffs
    constexpr int kNumPerChannels = QUANTIZATION_GROUPSIZE;
    constexpr int kNumScales = kHidden / kNumPerChannels;
    constexpr int num_scales = kNumScales;
    const size_t hidden_bytes = kHidden * (kUseQuant8Bit ? sizeof(__hip_fp8_storage_t) : sizeof(hip_bfloat16));
    const size_t hidden_int4 = hidden_bytes / sizeof(int4);

    // Message package: hidden data, quant scales, index at source
    // NOTES: currently we have 3 reserved int fields for future use
    using vec_t = typename std::conditional<kUseQuant8Bit, int2, int4>::type;
    const size_t num_bytes_per_msg = sizeof(int4) +
        (kUseQuant8Bit ? (kHidden + kNumScales * sizeof(float)) : (kHidden * sizeof(hip_bfloat16)));
    const size_t num_int4_per_msg = num_bytes_per_msg / sizeof(int4);
    EP_DEVICE_ASSERT(num_bytes_per_msg % sizeof(int4) == 0);

    const size_t num_bytes_per_dispatch_msg_ll_opt = sizeof(int4) + std::max(kHidden * sizeof(hip_bfloat16), kHidden + num_scales * sizeof(float)); // same as config.hpp
    const auto num_bytes_per_msg_per_rank = num_tokens * num_bytes_per_msg + num_tokens * num_topk * sizeof(int64_t) + num_tokens * num_topk * sizeof(float);
    const auto max_num_bytes_per_msg_per_rank = num_max_dispatch_tokens_per_rank * (num_bytes_per_dispatch_msg_ll_opt + num_topk * sizeof(int64_t) + num_topk * sizeof(float));
    const auto ori_dispatch_recv_bytes = num_experts * num_max_dispatch_tokens_per_rank * num_bytes_per_dispatch_msg_ll_opt;
    // Expert counts
    constexpr int kNumMaxWarpGroups = 32;
    __shared__ int shared_num_tokens_sent_per_expert[kNumMaxWarpGroups];
    __shared__ int shared_slot_idx;
    constexpr int kNumElemsPerRead = sizeof(int4) / sizeof(hip_bfloat16);
    constexpr int kNumThreadPerGroup = QUANTIZATION_GROUPSIZE / kNumElemsPerRead;
    EP_DEVICE_ASSERT(kHidden % kNumElemsPerRead == 0);
    EP_STATIC_ASSERT(kNumElemsPerRead * kWarpSize % kNumPerChannels == 0, "Invalid vectorization");
    const auto num_threads = num_warps * kWarpSize;
    const size_t hidden_bf16_int4 = kHidden / kNumElemsPerRead;
    int local_node_expert_begin_idx = (num_local_node_experts) * local_node;
    int local_node_expert_end_idx = (num_local_node_experts) * (local_node + 1) - 1;
    // Sending phase
    if ((phases & LOW_LATENCY_SEND_PHASE) == 0)
        goto LOW_LATENCY_DISPATCH_RECV;

    // copy token and topk to Symmetric memory
    for (int token_idx = sm_id; token_idx < num_tokens; token_idx += num_sms) {
        const auto x_int4 = reinterpret_cast<const int4*>(x) + token_idx * hidden_bf16_int4;
        const auto rdma_x_src_idx = reinterpret_cast<int*>(reinterpret_cast<uint8_t*>(rdma_x) + token_idx * num_bytes_per_msg); // add node offset, supports num_topk <= kNumMaxTopK
        const auto rdma_x_vec = reinterpret_cast<vec_t*>(reinterpret_cast<uint8_t*>(rdma_x_src_idx) + sizeof(int4));
        const auto rdma_x_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(rdma_x_vec) + hidden_bytes);
        const auto rdma_x_topk = reinterpret_cast<int64_t*>(reinterpret_cast<uint8_t*>(rdma_x) + num_tokens * num_bytes_per_msg + token_idx * num_topk * sizeof(int64_t)); // The first area stores the token, and then the topk, and then topk_weights
        const auto rdma_x_topk_weights = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(rdma_x) +
                                    num_tokens * num_bytes_per_msg + num_tokens * num_topk * sizeof(int64_t) + token_idx * num_topk * sizeof(float)); // The first area stores the token, and then the topk.
        // Overlap top-k index read and source token index write
        //
        if (warp_id == 0 && lane_id < num_topk) {
            rdma_x_topk[lane_id] = (__ldg(topk_idx + token_idx * num_topk + lane_id));
        }
        if (warp_id == 1 && lane_id < num_topk) {
            rdma_x_topk_weights[lane_id] = (__ldg(topk_weights + token_idx * num_topk + lane_id));
        }
        thread_id == (2 * kWarpSize) ? (*rdma_x_src_idx = token_idx) : 0;

        __shared__ float channel_amaxf[kNumScales];
        if constexpr(kUseQuant8Bit && kQuantGroupSize == 0) {
            if (thread_id < kNumScales)
                channel_amaxf[thread_id] = 0.0f;
            __syncthreads();
        }

        // Quant cast
        #pragma unroll
        for (int i = thread_id; i < hidden_bf16_int4; i += num_threads) {
            // Read
            auto int4_value = __ldg(x_int4 + i);

            if constexpr (kUseQuant8Bit) {
                // Calculate local amax
                auto bf16_values = reinterpret_cast<hip_bfloat16*>(&int4_value);
                float fp32_values[kNumElemsPerRead];
                float amax = 0.0f, scale, scale_inv;
                #pragma unroll
                for (int j = 0; j < kNumElemsPerRead; ++ j) {
                    fp32_values[j] = static_cast<float>(bf16_values[j]);
                    amax = fmaxf(amax, fabsf(fp32_values[j]));
                }
                EP_STATIC_ASSERT(kNumElemsPerRead * kWarpSize / kNumPerChannels == 4, "Invalid vectorization");
                amax = warp_reduce_max<kNumThreadPerGroup>(amax);
                const int scale_offset = i * kNumElemsPerRead / QUANTIZATION_GROUPSIZE;

                if constexpr(kQuantGroupSize == 0) {
                    channel_amaxf[scale_offset] = fmaxf(amax, channel_amaxf[scale_offset]);
                } else {
                    calculate_quant8bit_scales<kQuantType>(amax, scale, scale_inv, fp8_round_scale);
                    if (lane_id % kNumThreadPerGroup == 0)
                        rdma_x_scales[scale_offset] = scale_inv;

                    // Cast into send buffer
                    vec_t int2_value;
                    pack_quantized_values<kQuantType, kNumElemsPerRead>(fp32_values, scale, int2_value);
                    rdma_x_vec[i] = int2_value;
                }
            } else {
                // Reinterpret-cast is for C++14 compatibility
                rdma_x_vec[i] = *reinterpret_cast<vec_t*>(&int4_value);
            }
        }
        __syncthreads();

        if constexpr(kUseQuant8Bit && kQuantGroupSize == 0) {
            float amax_per_token = 0.0f;
            for (int s = 0; s < kNumScales; s += kWarpSize) {
                int src_idx = s + lane_id;
                float tmp_amaxf = 0.0f;
                if (src_idx < kNumScales)
                    tmp_amaxf = channel_amaxf[src_idx];
                tmp_amaxf = warp_reduce_max<kWarpSize>(tmp_amaxf);
                channel_amaxf[0] = fmaxf(tmp_amaxf, channel_amaxf[0]);
                __syncthreads();
            }
            amax_per_token = channel_amaxf[0];

            float scale, scale_inv;
            calculate_quant8bit_scales<kQuantType>(amax_per_token, scale, scale_inv, fp8_round_scale);
            if (thread_id == 0)
                rdma_x_scales[0] = scale_inv;

            for (int i = thread_id; i < hidden_bf16_int4; i += num_threads) {
                auto int4_value = __ldg(x_int4 + i);
                auto bf16_values = reinterpret_cast<hip_bfloat16*>(&int4_value);
                vec_t int2_value;
                pack_quantized_values<kQuantType, kNumElemsPerRead>(bf16_values, scale, int2_value);
                rdma_x_vec[i] = int2_value;
            }
            __syncthreads();
        }
    }

    if (sm_id == num_sms - 1) {
        #pragma unroll
        for (int i = thread_id; i < num_next_clean_int; i += num_threads)
            next_clean[i] = 0;
    }
    // Number of nodes is generally less than 64.
    if (sm_id == num_sms - 2 && warp_id == 0) {
        #pragma unroll
        for (int i = lane_id; i < num_next_clean_node_tokens; i += kWarpSize)
            next_clean_node_tokens[i] = 0;
    }

    // clean node_topk_froward_rank_mask
    if (sm_id == num_sms - 3) {
        #pragma unroll
        for (int i = thread_id; i < nodes_nums * num_max_dispatch_tokens_per_rank; i += num_threads)
            node_topk_froward_rank_mask[i] = 0;
    }

    __threadfence_system();
    grid_barrier(global_atomic_counter, num_sms, true, 0, magic, rank);

    // send token and top-k index to the same rank in in other nodes
    if (sm_id == 0 && warp_id < nodes_nums && local_node != warp_id) {
        const auto dst_rank = (warp_id - local_node) * 8 + rank;
        const auto src_ptr = reinterpret_cast<int*>(reinterpret_cast<uint8_t*>(rdma_x));
        const auto dst_ptr = reinterpret_cast<int*>(reinterpret_cast<uint8_t*>(rdma_recv_x) + ori_dispatch_recv_bytes +
                                                        local_node * (max_num_bytes_per_msg_per_rank));
        internode_ll_putmem_nbi(
        reinterpret_cast<signed char*>(dst_ptr), reinterpret_cast<signed char*>(src_ptr), num_ranks, dst_rank, warp_id, num_bytes_per_msg_per_rank); // use warp_id qp

        // Waiting for all SMs to finish send token and top-k index to the same rank in in other nodes
        if (lane_id == 0) {
            // Notify the peer node of the same rank
            int64_t* dst_flag_ptr =(rdma_node_recv_flag + local_node);
            internode_ll_long_atomic_add_thread(dst_flag_ptr, -num_tokens - 1, num_ranks, dst_rank, warp_id); // use warp_id qp

        }
    }
        // Receiving phase
LOW_LATENCY_DISPATCH_RECV:
    if ((phases & LOW_LATENCY_RECV_PHASE) == 0)
        return;
    // After local token quantification, it can be forwarded to the local node first, achieving overlap between P2P and IB transmission.
    {
        // Process the local node's tokens first.
        {
            const auto node = local_node;
            const auto process_tokens = num_tokens;
            // work items: process_tokens * num_topk
            const int total_work = process_tokens * num_topk;
            const auto rdma_x_topk = topk_idx;
            const auto rdma_x_topk_weights = topk_weights;

            for (int work_idx = sm_id; work_idx < total_work; work_idx += num_sms) {
                const int token_idx = work_idx / num_topk;
                const int topk_slot = work_idx % num_topk;

                const auto rdma_x_src_idx = reinterpret_cast<int*>(
                    reinterpret_cast<uint8_t*>(rdma_x)
                    + token_idx * num_bytes_per_msg);

                auto dst_expert_idx = static_cast<int>(
                    __ldg(rdma_x_topk + token_idx * num_topk + topk_slot));

                if (dst_expert_idx >= local_node_expert_begin_idx && dst_expert_idx <= local_node_expert_end_idx) {
                    if (thread_id == 0) {
                        shared_slot_idx = atomicAdd(atomic_counter_per_expert + dst_expert_idx, 1);
                    }
                    __syncthreads();
                    int slot_idx = shared_slot_idx;
    #ifdef DEEPEP_DEVICE_DEBUG
                    if (slot_idx >= process_tokens && lane_id == 0) {
                        printf("rank %d topk recv error: node %d token_idx %d topk_slot %d "
                                "dst_expert_idx %d slot_idx %d process_tokens %d\n",
                                rank, node, token_idx, topk_slot,
                                dst_expert_idx, slot_idx, process_tokens);
                        assert(0);
                    }
    #endif

                    const auto dst_rank            = dst_expert_idx / num_local_experts;
                    const auto dst_expert_local_idx = dst_expert_idx % num_local_experts;

                    const auto src_ptr = reinterpret_cast<uint64_t>(rdma_x_src_idx);
                    const auto dst_ptr = reinterpret_cast<uint64_t>(rdma_recv_x)
                        + dst_expert_local_idx * num_ranks * num_max_dispatch_tokens_per_rank * num_bytes_per_msg
                        + rank * num_max_dispatch_tokens_per_rank * num_bytes_per_msg
                        + slot_idx * num_bytes_per_msg;

                    const auto dst_p2p_ptr = dst_rank == rank ? dst_ptr : get_nvl_buffer_p2p_ptr(
                        nvl_buffer_ptrs_shared, dst_rank, low_latency_buffer_idx,
                        send_buffer_stride, recv_buffer_stride,
                        signaling_buffer_bytes_aligned,
                        reinterpret_cast<uint64_t>(rdma_recv_x), dst_ptr);

                    {
                        const auto* src_int4_ptr = reinterpret_cast<const int4*>(src_ptr);
                        auto* dst_int4_ptr = reinterpret_cast<int4*>(dst_p2p_ptr);

                        for (int i = thread_id; i < num_int4_per_msg; i += num_threads) {
                            dst_int4_ptr[i] = src_int4_ptr[i];
                        }

                        if (thread_id == 0) {
                            auto dst_expert_weights =
                                __ldg(rdma_x_topk_weights + token_idx * num_topk + topk_slot);
                            auto* dst_weights_ptr = reinterpret_cast<float*>(reinterpret_cast<int*>(dst_p2p_ptr) + 1);
                            *dst_weights_ptr = dst_expert_weights;
                        }

                        if (thread_id == kWarpSize) {
                            uint32_t* this_node_forward_rank_mask = node_topk_froward_rank_mask + node * num_max_dispatch_tokens_per_rank;
                            const uint32_t bit = 1u << (dst_rank % NUM_MAX_NVL_PEERS);
                            atomicOr(this_node_forward_rank_mask + token_idx, bit);
                        }
                    }
                    // __threadfence_system();
                    __atomic_signal_fence(__ATOMIC_SEQ_CST);
                    __builtin_amdgcn_s_waitcnt(0);
                    __atomic_signal_fence(__ATOMIC_SEQ_CST);
                    asm volatile("s_barrier");
                    if (thread_id == 0)
                        atomic_add_release_global(atomic_finish_counter_per_expert + dst_expert_idx, 1);
                }
            } // work_idx loop
        }
    }

    if (sm_id == num_sms - 1 && warp_id < nodes_nums && local_node != warp_id) {
        if (lane_id == 0) {
            #ifdef DEEPEP_DEVICE_DEBUG
                long long int start;
                bool isTimeout = false;
                bool print_log = false;
                asm volatile("s_memtime %0\n"
                            "s_waitcnt lgkmcnt(0)\n"
                            : "=s"(start) :);
            #endif
            int this_node_tokens = -1;
            while ((this_node_tokens = ld_volatile_global(reinterpret_cast<int*>(rdma_node_recv_flag + warp_id))) == 0){
                __builtin_amdgcn_s_sleep(NUM_WAIT_CYCLES_TIMES_64);
                #ifdef DEEPEP_DEVICE_DEBUG
                    long long int now;
                    asm volatile("s_memtime %0\n"
                                "s_waitcnt lgkmcnt(0)\n"
                                : "=s"(now) :);
                    if ((now - start) > TIMEOUT_NCYCLES && (!print_log)) {
                        print_log = true;
                        printf("rank %d dispatch recv token topk and topk weights magic %d TIMEOUT at %s:%d  %s  block(%d,%d,%d) thread(%d,%d,%d)\n", rank, magic, __FILE__, __LINE__, __PRETTY_FUNCTION__,
                            blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.x, threadIdx.y, threadIdx.z);
                        // break;
                    }
                #endif
            };

            st_na_release((node_tokens + warp_id), -this_node_tokens - 1);
            // __hip_atomic_store((curr_xdp_reg), (uint32_t)XDP_FLUSH_VAL, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_SYSTEM);
            // __threadfence_system();
            // int* read_value_ptr = reinterpret_cast<int*>(rdma_node_recv_flag + nodes_nums);
            // *read_value_ptr = 0XEFEAABBC;
            // const auto write_dst_ptr = reinterpret_cast<int*>(reinterpret_cast<uint8_t*>(rdma_x) + warp_id * max_num_bytes_per_msg_per_rank + num_bytes_per_msg_per_rank - sizeof(int));
            // internode::shmem_int_get(read_value_ptr, write_dst_ptr, 1, rank); // use warp_id qp
            // {
            //     #ifdef DEEPEP_DEVICE_DEBUG
            //         long long int start;
            //         bool isTimeout = false;
            //         bool print_log = false;
            //         asm volatile("s_memtime %0\n"
            //                     "s_waitcnt lgkmcnt(0)\n"
            //                     : "=s"(start) :);
            //     #endif
            //     while ((*read_value_ptr == 0XEFEAABBC)) {
            //         internode::shmem_int_get(read_value_ptr, write_dst_ptr, 1, rank); // use warp_id qp
            //         __builtin_amdgcn_s_sleep(NUM_WAIT_CYCLES_TIMES_64);
            //         __threadfence_system();
            //         #ifdef DEEPEP_DEVICE_DEBUG
            //             long long int now;
            //             asm volatile("s_memtime %0\n"
            //                         "s_waitcnt lgkmcnt(0)\n"
            //                         : "=s"(now) :);
            //             if ((now - start) > TIMEOUT_NCYCLES && (!print_log)) {
            //                 print_log = true;
            //                 printf("rank %d dispatch shmem_int_get last recv int magic %d TIMEOUT at %s:%d  %s  block(%d,%d,%d) thread(%d,%d,%d)\n", rank, magic, __FILE__, __LINE__, __PRETTY_FUNCTION__,
            //                     blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.x, threadIdx.y, threadIdx.z);
            //             }
            //         #endif
            //     }
            // }

        }
    }
    if (sm_id == num_sms - 2) {
        if (thread_id == 0) {
            *recv_token_unique_counter = 0;
        }
        unsigned long long* recv_weights_expert_mask = reinterpret_cast<unsigned long long*>(packed_recv_src_info + num_local_experts * num_ranks * num_max_dispatch_tokens_per_rank);
        for (int i = thread_id; i < num_ranks * num_max_dispatch_tokens_per_rank; i += num_threads) {
            recv_weights_expert_mask[i] = 0;
        }
    }
    if (sm_id == num_sms - 3) {
        for (int i = thread_id; i < num_ranks * num_max_dispatch_tokens_per_rank; i += num_threads) {
            recv_token_unique_map[i] = -1;
        }
    }
    if (sm_id == num_sms - 4) {
        for (int i = thread_id; i < num_local_experts; i += num_threads) {
            packed_recv_count[i] = 0;
        }
    }
    __threadfence_system();
    grid_barrier(global_atomic_counter, num_sms * 2, true, 1, magic, rank, num_tokens, num_max_dispatch_tokens_per_rank, num_experts, num_ranks, num_topk, kHidden);
    // Once the rdma_node_recv_flag is received, cross-node tasks begin to be processed.
    // TODO: blocks are split when the number of nodes is too large.
    // For two-node tasks, no splitting is needed.
    {
        // loop node
        for (int node_loop = 0; node_loop < nodes_nums; ++node_loop) {
            const auto node = node_loop;
            if (node == local_node) continue;
            const auto process_tokens = __ldg((node_tokens + node));
            // work items: process_tokens * num_topk
            const int total_work = process_tokens * num_topk;
            int expert_offset = (num_local_node_experts) * (node - local_node);
            int rank_offset   = 8 * (node - local_node);
            const auto rdma_x_topk = reinterpret_cast<int64_t*>(reinterpret_cast<uint8_t*>(rdma_recv_x) + ori_dispatch_recv_bytes
                + node * max_num_bytes_per_msg_per_rank
                + process_tokens * num_bytes_per_msg);

            const auto rdma_x_topk_weights = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(rdma_recv_x) + ori_dispatch_recv_bytes
                + node * max_num_bytes_per_msg_per_rank
                + process_tokens * num_bytes_per_msg
                + process_tokens * num_topk * sizeof(int64_t));

            for (int work_idx = sm_id; work_idx < total_work; work_idx += num_sms) {
                const int token_idx = work_idx / num_topk;
                const int topk_slot = work_idx % num_topk;

                const auto rdma_x_src_idx = reinterpret_cast<int*>(reinterpret_cast<uint8_t*>(rdma_recv_x) + ori_dispatch_recv_bytes
                    + node * max_num_bytes_per_msg_per_rank
                    + token_idx * num_bytes_per_msg);

                auto dst_expert_idx = static_cast<int>(__ldg(rdma_x_topk + token_idx * num_topk + topk_slot));

                if (dst_expert_idx >= local_node_expert_begin_idx && dst_expert_idx <= local_node_expert_end_idx) {
                    if (thread_id == 0) {
                        shared_slot_idx = atomicAdd(atomic_counter_per_expert + dst_expert_idx + expert_offset, 1);
                    }
                    __syncthreads();
                    int slot_idx = shared_slot_idx;
    #ifdef DEEPEP_DEVICE_DEBUG
                    if (slot_idx >= process_tokens && lane_id == 0) {
                        printf("rank %d topk recv error: node %d token_idx %d topk_slot %d "
                               "dst_expert_idx %d slot_idx %d process_tokens %d\n",
                               rank, node, token_idx, topk_slot,
                               dst_expert_idx, slot_idx, process_tokens);
                        assert(0);
                    }
    #endif
                    const auto dst_rank            = dst_expert_idx / num_local_experts;
                    const auto dst_expert_local_idx = dst_expert_idx % num_local_experts;

                    const auto src_ptr = reinterpret_cast<uint64_t>(rdma_x_src_idx);
                    const auto dst_ptr = reinterpret_cast<uint64_t>(rdma_recv_x)
                        + dst_expert_local_idx * num_ranks * num_max_dispatch_tokens_per_rank * num_bytes_per_msg
                        + (rank + rank_offset) * num_max_dispatch_tokens_per_rank * num_bytes_per_msg
                        + slot_idx * num_bytes_per_msg;

                    const auto dst_p2p_ptr = dst_rank == rank ? dst_ptr : get_nvl_buffer_p2p_ptr(
                        nvl_buffer_ptrs_shared, dst_rank, low_latency_buffer_idx,
                        send_buffer_stride, recv_buffer_stride,
                        signaling_buffer_bytes_aligned,
                        reinterpret_cast<uint64_t>(rdma_recv_x), dst_ptr);

                    {
                        const auto* src_int4_ptr = reinterpret_cast<const int4*>(src_ptr);
                        auto* dst_int4_ptr = reinterpret_cast<int4*>(dst_p2p_ptr);

                        for (int i = thread_id; i < num_int4_per_msg; i += num_threads) {
                            dst_int4_ptr[i] = src_int4_ptr[i];
                        }

                        if (thread_id == 0) {
                            auto dst_expert_weights = __ldg(rdma_x_topk_weights + token_idx * num_topk + topk_slot);
                            auto* dst_weights_ptr = reinterpret_cast<float*>(reinterpret_cast<int*>(dst_p2p_ptr) + 1);
                            *dst_weights_ptr = dst_expert_weights;
                        }

                        if (thread_id == kWarpSize) {
                            uint32_t* this_node_forward_rank_mask = node_topk_froward_rank_mask + node * num_max_dispatch_tokens_per_rank;
                            const uint32_t bit = 1u << (dst_rank % NUM_MAX_NVL_PEERS);
                            atomicOr(this_node_forward_rank_mask + token_idx, bit);
                        }
                    }
                    // __threadfence_system();
                    __atomic_signal_fence(__ATOMIC_SEQ_CST);
                    __builtin_amdgcn_s_waitcnt(0);
                    __atomic_signal_fence(__ATOMIC_SEQ_CST);
                    asm volatile("s_barrier");
                    if (thread_id == 0)
                        atomic_add_release_global(atomic_finish_counter_per_expert + dst_expert_idx + expert_offset, 1);
                }
            } // work_idx loop
        } // node loop
    }

    if (sm_id >= grouped_sms) return;
    if (warp_id == num_warps - 1) {
        EP_DEVICE_ASSERT(num_sms > 1);
        if (sm_id == 0) {
            syncwarp();
            #pragma unroll
            for (int i = lane_id; i < num_experts; i += kWarpSize)
                atomic_add_release_global(atomic_finish_counter_per_expert + i, FINISHED_SUM_TAG);
        }
        // This SM should be responsible for some destination experts, read `topk_idx` for them
        int expert_count[kNumMaxWarpGroups] = {0};
        // If num_warps / num_topk is not divisible, for example, 288 experts = 64 CUs.
        // Experts counted in the same block will be across nodes.
        // assert ((num_sms / nodes_nums) * num_warp_groups == num_local_node_experts)
        // assert num_local_node_experts % num_warp_groups == 0
        int responsible_expert_static_node = sm_id / (grouped_sms / nodes_nums); // 0 ~ 63 / (64 / 2) = 0 ~ 1 or 0~63 / (64 / 6) = 0 ~ 3
        int expert_offset = (num_local_node_experts) * (responsible_expert_static_node - local_node);
        const auto expert_begin_idx = sm_id * num_warp_groups; // num_warp_groups is 4 or 5
        const auto expert_end_idx = min(expert_begin_idx + num_warp_groups, num_experts);
        const auto process_tokens = (responsible_expert_static_node == local_node) ? num_tokens : __ldg(node_tokens + responsible_expert_static_node);

        // Per lane count
        const auto rdma_x_topk = responsible_expert_static_node == local_node ? topk_idx : reinterpret_cast<int64_t*>(reinterpret_cast<uint8_t*>(rdma_recv_x) +
                        ori_dispatch_recv_bytes + responsible_expert_static_node * (max_num_bytes_per_msg_per_rank) + process_tokens * num_bytes_per_msg);
        #pragma unroll 8
        for (int i = lane_id; i < process_tokens * num_topk; i += kWarpSize) {
            auto idx = static_cast<int>(__ldg(rdma_x_topk + i));
            if (idx >= local_node_expert_begin_idx and idx <= local_node_expert_end_idx) { // Only count the number of expert tokens sent to this node.
                idx += expert_offset;
                if (idx >= expert_begin_idx and idx < expert_end_idx)
                    expert_count[idx - expert_begin_idx] ++;
            }
        }


        // Warp reduce
        #pragma unroll
        for (int i = expert_begin_idx; i < expert_end_idx; ++ i) {
            auto sum = warp_reduce_sum(expert_count[i - expert_begin_idx]);
            if (lane_id == 0) {
                shared_num_tokens_sent_per_expert[i - expert_begin_idx] = sum;
                atomic_add_release_global(atomic_finish_counter_per_expert + i, FINISHED_SUM_TAG - sum);
            }
        }
    }

    //revert sync_large_warp_counters to 0 for next sync
    __syncthreads();

    if (responsible_expert_idx < num_experts and sub_warp_id == 0 and lane_id == 0) {
        const auto responsible_notify_node = responsible_expert_idx / (num_local_node_experts);
        int expert_offset = (num_local_node_experts) * (responsible_notify_node - local_node);
        int rank_offset = 8 * (responsible_notify_node - local_node);
        const auto dst_rank = (responsible_expert_idx - expert_offset) / num_local_experts;
        const auto dst_expert_local_idx = (responsible_expert_idx - expert_offset) % num_local_experts;
        const auto num_tokens_sent = shared_num_tokens_sent_per_expert[responsible_expert_idx - sm_id * num_warp_groups]; // no need to sub expert_offset
        #ifdef DEEPEP_DEVICE_DEBUG
        const auto process_tokens = (responsible_notify_node == local_node) ? num_tokens : __ldg(node_tokens + responsible_notify_node);
        if (num_tokens_sent > process_tokens or num_tokens_sent < 0) {
            printf("rank %d topk recv error: responsible_expert_idx %d (num_experts: %d) num_tokens_sent %d, acual num_tokens is %d num_max_dispatch_tokens_per_rank %d para: num_warps %d num_topk %d\n",
                rank, responsible_expert_idx, num_experts, num_tokens_sent, process_tokens, num_max_dispatch_tokens_per_rank, num_warps, num_topk);
            assert(0);
        }
        #endif

        // Wait local sends issued and send expert counts
        #ifdef DEEPEP_DEVICE_DEBUG
            long long int start;
            bool isTimeout = false;
            bool print_log = false;
            asm volatile("s_memtime %0\n"
                        "s_waitcnt lgkmcnt(0)\n"
                        : "=s"(start) :);
        #endif
        while (ld_volatile_global(atomic_finish_counter_per_expert + responsible_expert_idx) != FINISHED_SUM_TAG * 2) {
            __builtin_amdgcn_s_sleep(NUM_WAIT_CYCLES_TIMES_64);
            #ifdef DEEPEP_DEVICE_DEBUG
                long long int now;
                asm volatile("s_memtime %0\n"
                            "s_waitcnt lgkmcnt(0)\n"
                            : "=s"(now) :);
                if ((now - start) > TIMEOUT_NCYCLES && (!print_log)) {
                    print_log = true;
                    printf("rank %d dispatch Wait local sends issued and send expert counts magic %d TIMEOUT at %s:%d  %s  block(%d,%d,%d) thread(%d,%d,%d)\n", rank, magic ,__FILE__, __LINE__, __PRETTY_FUNCTION__,
                        blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.x, threadIdx.y, threadIdx.z);
                    // break;
                }
            #endif
            // __threadfence();
        }

        auto dst_ptr = reinterpret_cast<uint64_t>(rdma_recv_count + dst_expert_local_idx * num_ranks + rank + rank_offset);
        auto dst_p2p_ptr =  dst_rank == rank ? dst_ptr : get_nvl_buffer_p2p_ptr(
            nvl_buffer_ptrs_shared, dst_rank, low_latency_buffer_idx,
            send_buffer_stride, recv_buffer_stride, 0,
            reinterpret_cast<uint64_t>(rdma_recv_count), dst_ptr);

        st_na_release(reinterpret_cast<int *>(dst_p2p_ptr), -num_tokens_sent - 1);


        // Clean workspace for next use
        atomic_counter_per_expert[responsible_expert_idx] = 0;
        atomic_finish_counter_per_expert[responsible_expert_idx] = 0;

    }
    syncwarp();

    if (responsible_expert_idx < num_experts) {
        const auto src_rank = responsible_expert_idx / num_local_experts;
        const auto local_expert_idx = responsible_expert_idx % num_local_experts;
        const auto rdma_recv_x_uint8 = reinterpret_cast<uint8_t*>(rdma_recv_x) +
                local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank * num_bytes_per_msg +
                src_rank * num_max_dispatch_tokens_per_rank * num_bytes_per_msg;
        const auto recv_x_int4 = reinterpret_cast<int4*>(packed_recv_x) +
                local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank * hidden_int4;
        const auto recv_src_info = packed_recv_src_info + local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank;
        unsigned long long* recv_weights_expert_mask = reinterpret_cast<unsigned long long*>(packed_recv_src_info + num_local_experts * num_ranks * num_max_dispatch_tokens_per_rank);
        const auto recv_range = packed_recv_layout_range + local_expert_idx * num_ranks;

        // Shared between sub-warps in warp groups
        __shared__ int shared_num_recv_tokens[kNumMaxWarpGroups], shared_recv_token_begin_idx[kNumMaxWarpGroups];

        // Wait tokens to arrive
        // NOTES: use sub-warp 1 to overlap with sub-warp 0 when available
        int num_recv_tokens = 0, recv_token_begin_idx = 0;
        EP_DEVICE_ASSERT(num_warps_per_group > 0 and num_warp_groups <= kNumMaxWarpGroups);
        const int recv_wait_warp_id = num_warps_per_group > 1 ? 1 : 0;
        if (sub_warp_id == recv_wait_warp_id and lane_id == 0) {
        #ifdef DEEPEP_DEVICE_DEBUG
            long long int start;
            bool isTimeout = false;
            bool print_log = false;
            asm volatile("s_memtime %0\n"
                         "s_waitcnt lgkmcnt(0)\n"
                         : "=s"(start) :);
        #endif
            while ((num_recv_tokens = ld_volatile_global(reinterpret_cast<int*>(rdma_recv_count + local_expert_idx * num_ranks + src_rank))) == 0){
                __builtin_amdgcn_s_sleep(NUM_WAIT_CYCLES_TIMES_64);
                // __threadfence();
            #ifdef DEEPEP_DEVICE_DEBUG
                long long int now;
                asm volatile("s_memtime %0\n"
                            "s_waitcnt lgkmcnt(0)\n"
                            : "=s"(now) :);
                if ((now - start) > TIMEOUT_NCYCLES && (!print_log)) {
                    print_log = true;
                    printf("rank %d dispatch recv magic %d TIMEOUT at %s:%d  %s  block(%d,%d,%d) thread(%d,%d,%d)\n", rank, magic, __FILE__, __LINE__, __PRETTY_FUNCTION__,
                      blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.x, threadIdx.y, threadIdx.z);
                    // break;
                }
            #endif
            };
            num_recv_tokens = -num_recv_tokens - 1;
            recv_token_begin_idx = atomicAdd(packed_recv_count + local_expert_idx, num_recv_tokens);
            shared_num_recv_tokens[warp_group_id] = num_recv_tokens;
            shared_recv_token_begin_idx[warp_group_id] = recv_token_begin_idx;
            recv_range[src_rank] = pack2<int, int64_t>(num_recv_tokens, recv_token_begin_idx);
        }
        __threadfence();
        asm volatile("s_barrier");


        num_recv_tokens = shared_num_recv_tokens[warp_group_id];
        recv_token_begin_idx = shared_recv_token_begin_idx[warp_group_id];

        // Copy tokens
        EP_DEVICE_ASSERT(num_scales <= 64);
        for (int i = sub_warp_id; i < num_recv_tokens; i += num_warps_per_group) {
            // Copy source info
            const auto src_src_idx = reinterpret_cast<int*>(rdma_recv_x_uint8 + i * num_bytes_per_msg);

            if (lane_id == 0) {
                const int recv_src_info_idx = ld_nc_global(src_src_idx);
                #ifdef DEEPEP_DEVICE_DEBUG
                // not if (recv_src_info_idx < 0 or recv_src_info_idx >= process_tokens or num_recv_tokens > process_tokens)
                // Because tokens may be unbalanced.
                if (recv_src_info_idx < 0) {
                    printf("rank %d recv_src_info_idx recv error: responsible_expert_idx %d (num_experts: %d) num_recv_tokens %d, token idx: %d, recv_src_info_idx %d, acual num_tokens is %d num_max_dispatch_tokens_per_rank %d para: num_warps %d num_topk %d\n",
                        rank, responsible_expert_idx, num_experts, num_recv_tokens, i, recv_src_info_idx, num_tokens, num_max_dispatch_tokens_per_rank, num_warps, num_topk);
                    assert(0);
                }
                #endif
                const int flat_key = src_rank * num_max_dispatch_tokens_per_rank + recv_src_info_idx;
                const int local_weight = ld_nc_global(reinterpret_cast<int*>(src_src_idx + 1));
                recv_src_info[flat_key] = pack2<int, int64_t>(recv_token_begin_idx + i, local_weight);
                const unsigned long long bit = 1ull << local_expert_idx;
                atomicOr(recv_weights_expert_mask + flat_key, bit);
                const int node_meta_stride = 8 * num_max_dispatch_tokens_per_rank;

                const int old = atomicCAS(recv_token_unique_map + flat_key, -1, -2);
                if (old == -1) {
                    const int unique_idx = atomicAdd(recv_token_unique_counter, 1); // Unified storage
                    #ifdef DEEPEP_DEVICE_DEBUG
                    if (unique_idx > num_ranks * num_max_dispatch_tokens_per_rank) {
                        printf("rank %d recv_token_unique_counter recv error: responsible_expert_idx %d (num_experts: %d) num_recv_tokens %d, token idx: %d, unique_idx %d, acual num_tokens is %d num_max_dispatch_tokens_per_rank %d para: num_warps %d num_topk %d\n",
                            rank, responsible_expert_idx, num_experts, num_recv_tokens, i, unique_idx, num_tokens, num_max_dispatch_tokens_per_rank, num_warps, num_topk);
                        assert(0);
                    }
                    #endif
                    recv_token_meta[unique_idx] = pack2<int, int64_t>(src_rank, recv_src_info_idx); // low 32 bit is src_rank, high 32 bit is recv_src_info_idx
                    st_na_release(recv_token_unique_map + flat_key, unique_idx);
                }
            }

            syncwarp();

            // Copy data
            // NOTES: only 2 load iterations for 7K hidden with 7 unrolls
            const auto src_data = reinterpret_cast<int4*>(reinterpret_cast<uint8_t*>(src_src_idx) + sizeof(int4));
            const auto dst_data = recv_x_int4 + (recv_token_begin_idx + i) * hidden_int4;
            UNROLLED_WARP_COPY(8, lane_id, hidden_int4, dst_data, src_data, ld_nc_global, st_na_global);

            // Copy scales
            if constexpr (kUseQuant8Bit) {
                const auto num_aligned_scales = ALIGN<int>(kNumScales, sizeof(float) / sizeof(scale_t));
                const auto recv_x_scales = static_cast<scale_t*>(packed_recv_x_scales) +
                        local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank *
                        (kQuantGroupSize == 0 ? 1 : num_aligned_scales);
                const auto src_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(src_data) + hidden_bytes);
                const auto num_elems_per_pack = static_cast<int>(sizeof(packed_t) / sizeof(scale_t));
                const auto token_idx = recv_token_begin_idx + i;
                const auto token_stride = num_elems_per_pack;
                const auto pack_stride = num_ranks * num_max_dispatch_tokens_per_rank * num_elems_per_pack;

                if constexpr(kQuantGroupSize == 0) {
                    if (lane_id == 0)
                        recv_x_scales[token_idx] = ld_nc_global(src_scales);
                } else {
                    if (lane_id < kNumScales) {
                        const auto pack_idx = lane_id / num_elems_per_pack;
                        const auto elem_idx = lane_id % num_elems_per_pack;
                        auto scale = extract_required_scale_format<kUseUE8M0>(ld_nc_global(src_scales + lane_id));
                        recv_x_scales[token_idx * token_stride + pack_idx * pack_stride + elem_idx] = scale;
                    }
                    if (lane_id + kWarpSize < kNumScales) {
                        const auto pack_idx = (lane_id + kWarpSize) / num_elems_per_pack;
                        const auto elem_idx = (lane_id + kWarpSize) % num_elems_per_pack;
                        auto scale = extract_required_scale_format<kUseUE8M0>(ld_nc_global(src_scales + lane_id + kWarpSize));
                        recv_x_scales[token_idx * token_stride + pack_idx * pack_stride + elem_idx] = scale;
                    }
                }
            }
        }
    } else {
        asm volatile("s_barrier");
    }

}

void dispatch_ll_layered_opt(void* packed_recv_x, void* packed_recv_x_scales,
                            int64_t* packed_recv_src_info, float* packed_recv_weight_info, int64_t* packed_recv_layout_range,
                            int* packed_recv_count,
                            int* global_atomic_counter,
                            int*  recv_token_unique_map,      // [num_ranks * num_max_dispatch_tokens_per_rank], init=-1
                            int*  recv_token_unique_counter,
                            int64_t* recv_token_meta,
                            void* rdma_recv_x, int64_t* rdma_recv_count, int64_t* rdma_node_recv_flag, void* rdma_x,
                            const void* x, const int64_t* topk_idx, const float* topk_weights, uint32_t* node_topk_froward_rank_mask, int* node_tokens,
                            int64_t* next_clean, int num_next_clean_int, int64_t* next_clean_node_tokens, int num_next_clean_node_tokens,
                            int num_tokens, int hidden, int num_max_dispatch_tokens_per_rank,
                            int num_topk, int num_experts, int rank, int num_ranks, volatile uint32_t* curr_xdp_reg,
                            void** nvl_buffer_ptrs, int low_latency_buffer_idx, size_t signaling_buffer_bytes_aligned,
                            size_t send_buffer_bytes, size_t send_buffer_stride, size_t recv_buffer_stride,
                            int quant_type, int quant_group_size, bool fp8_round_scale,
                            void* workspace, int num_device_sms, hipStream_t stream, int phases) {

    constexpr int kLayeredOptMinSms = 48;
    constexpr int kLayeredOptMaxSms = 80;
    constexpr int kNumMaxTopK = 16;
    constexpr int kNumMaxExperts = 896;
    EP_HOST_ASSERT(num_ranks >= NUM_MAX_NVL_PEERS and num_ranks % NUM_MAX_NVL_PEERS == 0);
    EP_HOST_ASSERT(num_topk <= kNumMaxTopK);
    EP_HOST_ASSERT(num_experts <= kNumMaxExperts);
    EP_HOST_ASSERT(num_experts / num_ranks <= 64);
    EP_HOST_ASSERT(quant_type >= 0 && quant_type <= 3);
    EP_HOST_ASSERT(quant_group_size == 0 || quant_group_size == QUANTIZATION_GROUPSIZE);
    EP_HOST_ASSERT(quant_type != 3 || (fp8_round_scale && quant_group_size == QUANTIZATION_GROUPSIZE));
    const int num_nodes = num_ranks / NUM_MAX_NVL_PEERS;
    const auto ll_cfg = get_low_latency_launch_config(num_experts, num_device_sms,
                                                      kLayeredOptMinSms, kLayeredOptMaxSms,
                                                      num_topk, 16, num_nodes);
    const auto num_warp_groups = ll_cfg.num_warp_groups;
    const auto num_warps_per_group = ll_cfg.num_warps_per_group;
    const auto num_warps = ll_cfg.num_warps;
    const auto grouped_sms = ll_cfg.num_sms;
    const auto num_sms = num_device_sms;

    // Workspace checks
    auto atomic_counter_per_expert = reinterpret_cast<int*>(workspace);
    auto atomic_finish_counter_per_expert = atomic_counter_per_expert + num_experts;
    EP_HOST_ASSERT(num_experts * sizeof(int) * 2 <= NUM_WORKSPACE_BYTES);
    int magic = call_nums;
    #ifdef DEEPEP_DEVICE_DEBUG
    if (magic > 0) {
        printf("rank %d ll_layered_opt dispatch launch config num_sms %d num_warps %d, num_tokens %d (num_max_dispatch_tokens_per_rank %d) num_experts %d num_ranks %d num_topk %d hidden %d magic %d\n",
            rank, num_sms, num_warps, num_tokens, num_max_dispatch_tokens_per_rank, num_experts, num_ranks, num_topk, hidden, magic);
            fflush(stdout);
    }
    #endif


#define DISPATCH_LAUNCH_CASE(hidden) { \
    auto dispatch_func = dispatch_ll_layered_opt<hidden, 0, 0>; \
    if (quant_group_size == 0) { \
        switch (quant_type) { \
            case 1: dispatch_func = dispatch_ll_layered_opt<hidden, 1, 0>; break; \
            case 2: dispatch_func = dispatch_ll_layered_opt<hidden, 2, 0>; break; \
        } \
    } else { \
        switch (quant_type) { \
            case 1: dispatch_func = dispatch_ll_layered_opt<hidden, 1, QUANTIZATION_GROUPSIZE>; break; \
            case 2: dispatch_func = dispatch_ll_layered_opt<hidden, 2, QUANTIZATION_GROUPSIZE>; break; \
            case 3: dispatch_func = dispatch_ll_layered_opt<hidden, 3, QUANTIZATION_GROUPSIZE>; break; \
        } \
    } \
    LAUNCH_KERNEL_NON_COOPERATIVE(&cfg, dispatch_func, \
              packed_recv_x, packed_recv_x_scales, \
              packed_recv_src_info, packed_recv_weight_info, packed_recv_layout_range, \
              packed_recv_count, \
              global_atomic_counter, \
              recv_token_unique_map, \
              recv_token_unique_counter, \
              recv_token_meta, \
              rdma_recv_x, rdma_recv_count, rdma_node_recv_flag, rdma_x, \
              x, topk_idx, topk_weights, node_topk_froward_rank_mask, node_tokens, \
              atomic_counter_per_expert, atomic_finish_counter_per_expert, \
              next_clean, num_next_clean_int, next_clean_node_tokens, num_next_clean_node_tokens, magic,\
              num_tokens, num_max_dispatch_tokens_per_rank, \
              num_topk, num_experts, rank, num_ranks, curr_xdp_reg, \
              nvl_buffer_ptrs, low_latency_buffer_idx, signaling_buffer_bytes_aligned, send_buffer_bytes, send_buffer_stride, recv_buffer_stride, \
              num_warp_groups, num_warps_per_group, grouped_sms, fp8_round_scale, phases); } break

    SETUP_LAUNCH_CONFIG(num_sms, num_warps * kWarpSize, stream);
    SWITCH_HIDDEN(DISPATCH_LAUNCH_CASE);
#undef DISPATCH_LAUNCH_CASE
}

template <bool kUseSBO, int kHidden, int kNumMaxTopk, int kNumMaxExperts>
__global__ __launch_bounds__(1024, 1) void
combine_ll_layered_opt(void* combined_x,
        void* rdma_recv_x, int64_t* rdma_recv_flag, int64_t* rdma_node_recv_flag, void* rdma_send_x,
        const void* x, const int64_t* topk_idx, const float* topk_weights, const uint32_t* node_topk_froward_rank_mask, int* node_tokens,
        const int64_t* src_info, const float* weight_info, const int64_t* layout_range,
        const int* packed_recv_count, const int* comp_signal, int block_m, int threshold,
        int* global_atomic_counter,
        int*  recv_token_unique_counter,
        int64_t* recv_token_meta,
        int64_t* next_clean, int num_next_clean_int, int64_t* next_clean_node_tokens, int num_next_clean_node_tokens, int magic,
        int* atomic_clean_flag,
        int* atomic_counter_per_node,
        int num_combined_tokens, int hidden, int num_topk,
        int num_max_dispatch_tokens_per_rank,
        int num_experts, int rank, int num_ranks, volatile uint32_t* curr_xdp_reg,
        void** nvl_buffer_ptrs, int low_latency_buffer_idx, size_t signaling_buffer_bytes_aligned,
        size_t send_buffer_bytes, size_t send_buffer_stride, size_t recv_buffer_stride,
        int num_warp_groups, int num_warps_per_group,
        int phases) {

    const auto sm_id = static_cast<int>(blockIdx.x);
    const auto num_sms = static_cast<int>(gridDim.x);
    const auto thread_id = static_cast<int>(threadIdx.x);
    const auto num_threads = static_cast<int>(blockDim.x);
    const auto warp_id = thread_id / kWarpSize, lane_id = get_lane_id();
    const auto num_local_experts = num_experts / num_ranks;

    const auto nodes_nums = num_ranks / 8;
    const auto local_node = rank / 8;
    const auto num_local_node_experts = num_experts / nodes_nums;
    __shared__ uint32_t shared_mask_rank;
    // __shared__ int64_t shared_meta;
    // __shared__ uint32_t shared_expert_mask;
    __shared__ uint64_t nvl_buffer_ptrs_shared[2 * NUM_MAX_NVL_PEERS];
    if (thread_id < 2 * NUM_MAX_NVL_PEERS)
        nvl_buffer_ptrs_shared[thread_id] = reinterpret_cast<uint64_t>(nvl_buffer_ptrs[thread_id]);
    // __syncthreads();

    // Data type staffs
    constexpr int kNumElemsPerInt4 = sizeof(int4) / sizeof(hip_bfloat16);
    const size_t hidden_bf16_int4 = kHidden / kNumElemsPerInt4;

    // Message package
    // BF16 mode: always use BF16 for hidden data (ignoring the extra flag slot)
    constexpr size_t num_bytes_per_slot = kHidden * sizeof(hip_bfloat16);
    EP_STATIC_ASSERT(num_bytes_per_slot % sizeof(int4) == 0, "Invalid vectorization");

    size_t combine_recv_buffer_bytes_per_rank = nodes_nums * num_max_dispatch_tokens_per_rank * num_bytes_per_slot;
    const auto ori_combine_send_bytes = num_ranks * num_max_dispatch_tokens_per_rank * num_bytes_per_slot;
    const auto rdma_send_x_vec = reinterpret_cast<uint8_t*>(rdma_send_x); // Only save data from the local node.
    const auto rdma_recv_x_vec = reinterpret_cast<uint8_t*>(rdma_recv_x);

    const int remote_node_count = max(nodes_nums - 1, 0);
    const int local_low_rank = local_node * 8;
    const int local_high_rank = (local_node + 1) * 8;

    // Sending phase
    if ((phases & LOW_LATENCY_SEND_PHASE) == 0)
        goto LOW_LATENCY_COMBINE_RECV;

    // First, store the local tokens in their corresponding weighted locations.
    {
        const int all_loop_token_nums = __ldg(recv_token_unique_counter); // Thread 0 reads data and saves it using LDS.
        for (int token_local_idx = sm_id; token_local_idx < all_loop_token_nums; token_local_idx += num_sms)
        {
            // if (thread_id == 0) {
            //     shared_meta = recv_token_meta[token_local_idx];
            //     const int dst_rank = static_cast<int>(shared_meta & 0xffffffff);
            //     const int token_src_idx = static_cast<int>(shared_meta >> 32);
            //     const int flat_idx = dst_rank * num_max_dispatch_tokens_per_rank + token_src_idx;
            //     const unsigned int* weights_expert_mask = reinterpret_cast<const unsigned int*>(src_info + num_local_experts * num_ranks * num_max_dispatch_tokens_per_rank);
            //     shared_expert_mask = __ldg(weights_expert_mask + flat_idx);
            // }
            // __syncthreads();
            // const int64_t meta        = shared_meta;
            // const int  dst_rank    = static_cast<int>(meta & 0xffffffff);
            // const int  token_src_idx = static_cast<int>(meta >> 32);
            // const int  flat_idx           = dst_rank * num_max_dispatch_tokens_per_rank + token_src_idx;
            // const unsigned int  expert_mask = shared_expert_mask;

            const int64_t meta        = recv_token_meta[token_local_idx];
            const int  dst_rank    = static_cast<int>(meta & 0xffffffff);
            const int  token_src_idx = static_cast<int>(meta >> 32);
            const int  flat_idx           = dst_rank * num_max_dispatch_tokens_per_rank + token_src_idx;
            const unsigned long long* weights_expert_mask = reinterpret_cast<const unsigned long long*>(src_info + num_local_experts * num_ranks * num_max_dispatch_tokens_per_rank);
            const unsigned long long expert_mask = __ldg(weights_expert_mask + flat_idx);
            // expert_mask cannot be 0 because the tokens being iterated over have already been filtered.
            // if (expert_mask == 0) continue;

            if constexpr (kUseSBO) {
                if (thread_id == 0) {
                    const int num_signals_per_expert = ceil_div(num_ranks * num_max_dispatch_tokens_per_rank, block_m);
                    #pragma unroll
                    for (int j = 0; j < num_local_experts; ++j) {
                        if (expert_mask & (1ull << j)) {
                            const int64_t idx_weight = __ldg(src_info + j * num_ranks * num_max_dispatch_tokens_per_rank + flat_idx);
                            const int packed_recv_idx = static_cast<int>(idx_weight & 0xffffffff);
                            EP_DEVICE_ASSERT(packed_recv_idx >= 0 and packed_recv_idx < packed_recv_count[j]);
                            const int* gemm_comp_signal = comp_signal + j * num_signals_per_expert + packed_recv_idx / block_m;
                            while (ld_acquire_global(gemm_comp_signal) != threshold);
                        }
                    }
                }
                __syncthreads();
            }

            for (int hidden_idx = thread_id; hidden_idx < hidden_bf16_int4; hidden_idx += num_threads) {
                float combined_values[kNumElemsPerInt4] = {0.0f};
                #pragma unroll
                for (int j = 0; j < num_local_experts; ++j) {
                    if (expert_mask & (1ull << j)) {
                        // weight_info and src_info can be concatenated.
                        const int64_t idx_weight = __ldg(src_info + j * num_ranks * num_max_dispatch_tokens_per_rank + flat_idx);
                        const int pack_recv_src_idx = static_cast<int>(idx_weight & 0xffffffff);
                        const int weight_int = static_cast<int>(idx_weight >> 32);
                        const float weight = *(reinterpret_cast<const float*>(&weight_int));
                        const auto local_x = reinterpret_cast<const int4*>(x) +
                            j * num_ranks * num_max_dispatch_tokens_per_rank * hidden_bf16_int4;
                        const auto src_buffer_row = local_x + pack_recv_src_idx * hidden_bf16_int4;
                        auto x_vec = ld_nc_global(src_buffer_row + hidden_idx);
                        const auto x_bf16 = reinterpret_cast<hip_bfloat16*>(&x_vec);
                        #pragma unroll
                        for (int k = 0; k < kNumElemsPerInt4; ++k)
                            combined_values[k] += static_cast<float>(x_bf16[k]) * weight;
                    }
                }
                // If `expert_mask` is 0, the following code is unnecessary, but it won't affect correctness.
                // expert_mask cannot be 0 because the tokens being iterated over have already been filtered.
                auto combined_bf16 = reinterpret_cast<hip_bfloat16*>(combined_values);
                #pragma unroll
                for (int k = 0; k < kNumElemsPerInt4; ++k)
                    combined_bf16[k] = static_cast<hip_bfloat16>(combined_values[k]);

                const int4 combined_int4 = *reinterpret_cast<int4*>(combined_values);

                auto rdma_buffer_row = reinterpret_cast<int4*>(reinterpret_cast<uint8_t*>(rdma_send_x_vec) + (dst_rank * num_max_dispatch_tokens_per_rank + token_src_idx) * num_bytes_per_slot);
                rdma_buffer_row[hidden_idx] = combined_int4;
            }
        }
    }
    if (sm_id == num_sms - 1) {
        for (int i = thread_id; i < nodes_nums; i += num_threads) {
            atomic_counter_per_node[i] = 0;
        }
    }
    // Number of nodes is generally less than 64.
    if (sm_id == num_sms - 2 && warp_id == 0) {
        #pragma unroll
        for (int i = lane_id; i < num_next_clean_node_tokens; i += kWarpSize)
            next_clean_node_tokens[i] = 0;
    }
    if (sm_id == num_sms - 3) {
        #pragma unroll
        for (int i = thread_id; i < num_next_clean_int; i += num_threads)
            next_clean[i] = 0;
    }
    __threadfence_system();
    grid_barrier(global_atomic_counter, num_sms, false, 0, magic, rank);
    // P2P read reads data for all ranks it is responsible for: rank and peer rank of all nodes
    // Inter-node synchronization is required to ensure data （rdma send） for other ranks is ready.
    // TODO: Try using only 8 threads for one warp only in block 0, or using 8 warps only in block 0.
    if (sm_id == 0 && warp_id < 8 && lane_id == 0 && warp_id != (rank % 8)) {
        // It is responsible for notifying dst_rank on this node that the local `dst_rank` data (in rdma send) is ready.
        const auto dst_rank = local_node * 8 + warp_id;
        auto dst_ptr = reinterpret_cast<uint64_t>(rdma_recv_flag + rank);
        auto dst_p2p_ptr = get_nvl_buffer_p2p_ptr(
            nvl_buffer_ptrs_shared, dst_rank, low_latency_buffer_idx,
            send_buffer_stride, recv_buffer_stride, 0,
            reinterpret_cast<uint64_t>(rdma_recv_flag), dst_ptr);
        st_na_release(reinterpret_cast<int*>(dst_p2p_ptr), 1);

        // It waits for `dst_rank` to prepare data to be sent to the local rank.
        #ifdef DEEPEP_DEVICE_DEBUG
                long long int start;
                bool isTimeout = false;
                bool print_log = false;
                asm volatile("s_memtime %0\n"
                            "s_waitcnt lgkmcnt(0)\n"
                            : "=s"(start) :);
        #endif
        while (ld_volatile_global(reinterpret_cast<int*>(rdma_recv_flag + dst_rank)) == 0) {
            __builtin_amdgcn_s_sleep(NUM_WAIT_CYCLES_TIMES_64);
            #ifdef DEEPEP_DEVICE_DEBUG
                long long int now;
                asm volatile("s_memtime %0\n"
                            "s_waitcnt lgkmcnt(0)\n"
                            : "=s"(now) :);
                if ((now - start) > TIMEOUT_NCYCLES && (!print_log)) {
                    print_log = true;
                    printf("rank %d combine waits for dst_rank to prepare data to be sent to the local rank magic %d TIMEOUT at %s:%d  %s  block(%d,%d,%d) thread(%d,%d,%d)\n", rank, magic, __FILE__, __LINE__, __PRETTY_FUNCTION__,
                        blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.x, threadIdx.y, threadIdx.z);
                    // break;
                }
            #endif
        }

    }
    __threadfence_system();
    grid_barrier(global_atomic_counter, 2 * num_sms, false, 1, magic, rank);

    // All CUs process the cross-node tokens first, initiating IB transmissions in advance,
    // and then processing the intra-node implementations to address the overlap between P2P and IB transmissions.
    {
        const int inter_block_id = sm_id;
        const int base_blocks_per_remote = num_sms / remote_node_count;
        const int extra_blocks = num_sms % remote_node_count;
        int remote_node = -1;
        int inter_block_rank = 0;
        int inter_blocks_for_node = 0;
        int remote_prefix = 0;
        for (int remote_slot = 0; remote_slot < remote_node_count; ++remote_slot) {
            const int blocks_for_slot = base_blocks_per_remote + (remote_slot < extra_blocks ? 1 : 0);
            if (inter_block_id < remote_prefix + blocks_for_slot) {
                remote_node = remote_slot >= local_node ? remote_slot + 1 : remote_slot;
                inter_block_rank = inter_block_id - remote_prefix;
                inter_blocks_for_node = blocks_for_slot;
                break;
            }
            remote_prefix += blocks_for_slot;
        }
        const auto process_tokens = __ldg(node_tokens + remote_node);
        // Block grouping optimization when tokens are imbalanced
        // This is only effective when the number of tokens is large; it's unnecessary for small token scenarios.
        // const int inter_block_id = sm_id;
        // int remote_tokens[MAX_NODES];
        // int total_remote_tokens = 0;
        // for (int s = 0; s < remote_node_count; ++s) {
        //     const int n = s >= local_node ? s + 1 : s;
        //     remote_tokens[s] = __ldg(node_tokens + n);
        //     total_remote_tokens += remote_tokens[s];
        // }
        // // Block groups are allocated proportionally to the number of tokens.
        // int remote_node = -1;
        // int inter_block_rank = 0;
        // int inter_blocks_for_node = 0;
        // if (total_remote_tokens > 0) {
        //     int remote_prefix = 0;
        //     for (int s = 0; s < remote_node_count; ++s) {
        //         const int n = s >= local_node ? s + 1 : s;
        //         const int blocks_for_slot = (s == remote_node_count - 1)
        //             ? (num_sms - remote_prefix)
        //             : max(1, remote_tokens[s] * num_sms / total_remote_tokens);

        //         if (inter_block_id < remote_prefix + blocks_for_slot) {
        //             remote_node           = n;
        //             inter_block_rank      = inter_block_id - remote_prefix;
        //             inter_blocks_for_node = blocks_for_slot;
        //             break;
        //         }
        //         remote_prefix += blocks_for_slot;
        //     }
        // }
        // const int process_tokens = remote_tokens[remote_node < local_node ? remote_node : remote_node - 1];
        for (int token_idx = inter_block_rank; token_idx < process_tokens; token_idx += inter_blocks_for_node) { // 0~128 loop
            {
                const int loop_node = remote_node;
                const int responsible_rank = (loop_node - local_node) * 8 + rank;
                const uint32_t* responsible_node_topk_froward_rank_mask = (node_topk_froward_rank_mask + loop_node * num_max_dispatch_tokens_per_rank);
                if (thread_id == 0) {
                    shared_mask_rank = __ldg(responsible_node_topk_froward_rank_mask + token_idx);
                }
                __syncthreads();
                uint32_t mask_rank = shared_mask_rank;
                if (mask_rank == 0) continue;
                for (int hidden_idx = thread_id; hidden_idx < hidden_bf16_int4; hidden_idx += num_threads) {
                    float combined_values[kNumElemsPerInt4] = {0.0f};
                    const uint64_t rdma_buffer_row_ptr = reinterpret_cast<uint64_t>(reinterpret_cast<uint8_t*>(rdma_send_x_vec) + (responsible_rank * num_max_dispatch_tokens_per_rank + token_idx) * num_bytes_per_slot);
                    #pragma unroll
                    for (int i = 0; i < NUM_MAX_NVL_PEERS; ++ i) {
                        if (!(mask_rank & (1U << i))) continue;
                        const int dst_rank = local_low_rank + i;
                        auto read_dst_p2p_ptr = dst_rank == rank ? rdma_buffer_row_ptr : get_nvl_buffer_p2p_ptr(
                            nvl_buffer_ptrs_shared, dst_rank, low_latency_buffer_idx,
                            send_buffer_stride, recv_buffer_stride, 0,
                            reinterpret_cast<uint64_t>(rdma_send_x), rdma_buffer_row_ptr, true);
                        auto rdma_buffer_row = reinterpret_cast<int4*>(read_dst_p2p_ptr);
                        auto x_vec = ld_nc_global(rdma_buffer_row + hidden_idx);
                        const auto x_bf16 = reinterpret_cast<hip_bfloat16*>(&x_vec);

                        #pragma unroll
                        for (int j = 0; j < kNumElemsPerInt4; ++ j)
                            combined_values[j] += static_cast<float>(x_bf16[j]);
                    }

                    auto combined_bf16 = reinterpret_cast<hip_bfloat16*>(combined_values);
                    #pragma unroll
                    for (int k = 0; k < kNumElemsPerInt4; ++k)
                        combined_bf16[k] = static_cast<hip_bfloat16>(combined_values[k]);
                    const int4 combined_int4 = *reinterpret_cast<int4*>(combined_values);
                    auto rdma_buffer_row = reinterpret_cast<int4*>(reinterpret_cast<uint8_t*>(rdma_send_x_vec) + ori_combine_send_bytes + (loop_node * num_max_dispatch_tokens_per_rank + token_idx) * num_bytes_per_slot);
                    rdma_buffer_row[hidden_idx] = combined_int4;

                }
            }
        }
        __threadfence_system();
        grid_barrier(atomic_counter_per_node + remote_node, inter_blocks_for_node, false, 2, magic, rank);
            // All ranks on this node are responsible for ensuring that data sent to this rank and its peers with the same ID is ready.
        if (inter_block_rank == 0 && warp_id == 0) {
            const auto dst_rank = (remote_node - local_node) * 8 + rank;
            const auto src_ptr = reinterpret_cast<int*>(reinterpret_cast<uint8_t*>(rdma_send_x_vec) + ori_combine_send_bytes + remote_node * num_max_dispatch_tokens_per_rank * num_bytes_per_slot);
            const auto dst_ptr = reinterpret_cast<int*>(reinterpret_cast<uint8_t*>(rdma_recv_x_vec) + local_node * num_max_dispatch_tokens_per_rank * num_bytes_per_slot);

            internode_ll_putmem_nbi(
            reinterpret_cast<signed char*>(dst_ptr), reinterpret_cast<signed char*>(src_ptr), num_ranks, dst_rank, remote_node, process_tokens * num_bytes_per_slot); // use remote_node qp

            // Notify the peer node of the same rank
            int64_t* dst_flag_ptr =(rdma_node_recv_flag + local_node);
            if (lane_id == 0) {
                internode_ll_long_atomic_add_thread(dst_flag_ptr, 1, num_ranks, dst_rank, remote_node); // use remote_node qp

            }
        }
    }
    // After all CUs have processed the cross-node tokens, they then process the intra-node tokens.
    {
        // P2P read reads data for all ranks it is responsible for: rank and peer rank of all nodes
        // Iterates through the local rank and all peer ranks, then iterates through all ranks of the local node and sums them directly.
        int reverse_sm_id = num_sms - 1 - sm_id;
        for (int token_idx = reverse_sm_id; token_idx < num_combined_tokens; token_idx += num_sms) {

            {
                const int loop_node = local_node;
                const int responsible_rank = rank;
                const uint32_t* responsible_node_topk_froward_rank_mask = (node_topk_froward_rank_mask + loop_node * num_max_dispatch_tokens_per_rank);
                if (thread_id == 0) {
                    shared_mask_rank = __ldg(responsible_node_topk_froward_rank_mask + token_idx);
                }
                __syncthreads();
                uint32_t mask_rank = shared_mask_rank;
                if (mask_rank == 0) continue;
                const uint64_t rdma_buffer_row_ptr = reinterpret_cast<uint64_t>(reinterpret_cast<uint8_t*>(rdma_send_x_vec) + (responsible_rank * num_max_dispatch_tokens_per_rank + token_idx) * num_bytes_per_slot);
                for (int hidden_idx = thread_id; hidden_idx < hidden_bf16_int4; hidden_idx += num_threads) {
                    float combined_values[kNumElemsPerInt4] = {0.0f};
                    #pragma unroll
                    for (int i = 0; i < NUM_MAX_NVL_PEERS; ++ i) {
                        if (!(mask_rank & (1U << i))) continue;
                        const int dst_rank = local_low_rank + i;
                        auto read_dst_p2p_ptr = dst_rank == rank ? rdma_buffer_row_ptr : get_nvl_buffer_p2p_ptr(
                            nvl_buffer_ptrs_shared, dst_rank, low_latency_buffer_idx,
                            send_buffer_stride, recv_buffer_stride, 0,
                            reinterpret_cast<uint64_t>(rdma_send_x), rdma_buffer_row_ptr, true);
                        auto rdma_buffer_row = reinterpret_cast<int4*>(read_dst_p2p_ptr);
                        auto x_vec = ld_nc_global(rdma_buffer_row + hidden_idx);
                        const auto x_bf16 = reinterpret_cast<hip_bfloat16*>(&x_vec);

                        #pragma unroll
                        for (int j = 0; j < kNumElemsPerInt4; ++ j)
                            combined_values[j] += static_cast<float>(x_bf16[j]);
                    }

                    auto combined_bf16 = reinterpret_cast<hip_bfloat16*>(combined_values);
                    #pragma unroll
                    for (int k = 0; k < kNumElemsPerInt4; ++k)
                        combined_bf16[k] = static_cast<hip_bfloat16>(combined_values[k]);
                    const int4 combined_int4 = *reinterpret_cast<int4*>(combined_values);
                    auto rdma_buffer_row = reinterpret_cast<int4*>(reinterpret_cast<uint8_t*>(rdma_recv_x_vec) + (local_node * num_max_dispatch_tokens_per_rank + token_idx) * num_bytes_per_slot);
                    rdma_buffer_row[hidden_idx] = combined_int4;

                }
            }
        }
    }
// Receiving phase
LOW_LATENCY_COMBINE_RECV:
    if ((phases & LOW_LATENCY_RECV_PHASE) == 0)
        return;
    if (sm_id == 0 && warp_id < nodes_nums && local_node != warp_id) {
        if (lane_id == 0) {
            #ifdef DEEPEP_DEVICE_DEBUG
                long long int start;
                bool isTimeout = false;
                asm volatile("s_memtime %0\n"
                            "s_waitcnt lgkmcnt(0)\n"
                            : "=s"(start) :);
                bool print_log = false;
            #endif
            while ((ld_volatile_global(reinterpret_cast<int*>(rdma_node_recv_flag + warp_id))) == 0){
                __builtin_amdgcn_s_sleep(NUM_WAIT_CYCLES_TIMES_64);
                #ifdef DEEPEP_DEVICE_DEBUG
                    long long int now;
                    asm volatile("s_memtime %0\n"
                                "s_waitcnt lgkmcnt(0)\n"
                                : "=s"(now) :);
                    if ((now - start) > TIMEOUT_NCYCLES && (!print_log)) {
                        print_log = true;
                        printf("rank %d combine recv reduced token magic %d TIMEOUT at %s:%d  %s  block(%d,%d,%d) thread(%d,%d,%d)\n", rank, magic, __FILE__, __LINE__, __PRETTY_FUNCTION__,
                            blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.x, threadIdx.y, threadIdx.z);
                        // assert(0);
                        // break;
                    }
                #endif
            };

            // __hip_atomic_store((curr_xdp_reg), (uint32_t)XDP_FLUSH_VAL, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_SYSTEM);
            // __threadfence_system();
            // int* read_value_ptr = reinterpret_cast<int*>(rdma_node_recv_flag + nodes_nums);
            // *read_value_ptr = 0XEFEAABBC;
            // const auto process_tokens = __ldg(node_tokens + warp_id);
            // const auto write_dst_ptr = reinterpret_cast<int*>(reinterpret_cast<uint8_t*>(rdma_recv_x_vec) +
            //             warp_id * num_max_dispatch_tokens_per_rank * num_bytes_per_slot + process_tokens * num_bytes_per_slot - sizeof(int));
            // internode::shmem_int_get(read_value_ptr, write_dst_ptr, 1, rank); // use warp_id qp
            // {
            //     #ifdef DEEPEP_DEVICE_DEBUG
            //         long long int start;
            //         bool isTimeout = false;
            //         bool print_log = false;
            //         asm volatile("s_memtime %0\n"
            //                     "s_waitcnt lgkmcnt(0)\n"
            //                     : "=s"(start) :);
            //     #endif
            //     while ((*read_value_ptr == 0XEFEAABBC)) {
            //         internode::shmem_int_get(read_value_ptr, write_dst_ptr, 1, rank); // use warp_id qp
            //         __builtin_amdgcn_s_sleep(NUM_WAIT_CYCLES_TIMES_64);
            //         __threadfence_system();
            //         #ifdef DEEPEP_DEVICE_DEBUG
            //             long long int now;
            //             asm volatile("s_memtime %0\n"
            //                         "s_waitcnt lgkmcnt(0)\n"
            //                         : "=s"(now) :);
            //             if ((now - start) > TIMEOUT_NCYCLES && (!print_log)) {
            //                 print_log = true;
            //                 printf("rank %d combine shmem_int_get last recv int magic %d TIMEOUT at %s:%d  %s  block(%d,%d,%d) thread(%d,%d,%d)\n", rank, magic, __FILE__, __LINE__, __PRETTY_FUNCTION__,
            //                     blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.x, threadIdx.y, threadIdx.z);
            //             }
            //         #endif
            //     }
            // }
        }
    }
    __threadfence_system();
    grid_barrier(global_atomic_counter, 3 * num_sms, false, 3, magic, rank);

    // Reduce tokens with FP8 cast
    EP_DEVICE_ASSERT(num_topk <= kWarpSize);
    EP_STATIC_ASSERT(kHidden % (kWarpSize * kNumElemsPerInt4) == 0, "Invalid vectorization");
    // The local `rdma_recv_x` already contains the weighted data sent from all nodes.
    for (int token_idx = sm_id; token_idx < num_combined_tokens; token_idx += num_sms) {
        for (int hidden_idx = thread_id; hidden_idx < hidden_bf16_int4; hidden_idx += num_threads) {

            // Iterate through all received rank data and sum them directly.
            float combined_values[kNumElemsPerInt4] = {0.0f};
            uint mask_node = 0;
            // todo: record dst_node mask in dispatch, no need to loop num_topk count
            #pragma unroll
            for (int i = 0; i < num_topk; ++ i) { // It can be determined which ranks have meaningful data.
                auto reg_topk_idx = static_cast<int>(__ldg(topk_idx + token_idx * num_topk + i));
                if (reg_topk_idx < 0) continue;
                const int dst_node = reg_topk_idx / num_local_node_experts;
                if (mask_node & (1 << dst_node)) continue;
                mask_node |= 1 << dst_node;

                // Read from sources

                const int4* rdma_buffer_row = reinterpret_cast<const int4*>(reinterpret_cast<uint8_t*>(rdma_recv_x) + (dst_node * num_max_dispatch_tokens_per_rank + token_idx) * num_bytes_per_slot);

                auto x_vec = ld_nc_global((rdma_buffer_row) + hidden_idx);
                const auto x_bf16 = reinterpret_cast<hip_bfloat16*>(&x_vec);

                #pragma unroll
                for (int j = 0; j < kNumElemsPerInt4; ++ j)
                    combined_values[j] += static_cast<float>(x_bf16[j]);
            }

            // Write results
            int4& combined_int4 = *reinterpret_cast<int4*>(combined_values);
            auto combined_bf16 = reinterpret_cast<hip_bfloat16*>(&combined_values);
            #pragma unroll
            for (int j = 0; j < kNumElemsPerInt4; ++ j)
                combined_bf16[j] = static_cast<hip_bfloat16>(combined_values[j]);
            (reinterpret_cast<int4*>(combined_x) + token_idx * hidden_bf16_int4)[hidden_idx] = combined_int4;
        }
    }

}

template <bool kUseSBO>
void combine_ll_layered_opt_impl(void* combined_x,
                                 void* rdma_recv_x, int64_t* rdma_recv_flag, int64_t* rdma_node_recv_flag, void* rdma_send_x,
                                 const void* x, const int64_t* topk_idx, const float* topk_weights, const uint32_t* node_topk_froward_rank_mask, int* node_tokens,
                                 const int64_t* src_info, const float* weight_info, int* recv_token_unique_counter, int64_t* recv_token_meta,
                                 const int64_t* layout_range,
                                 const int* packed_recv_count, const int* comp_signal, int block_m, int threshold,
                                 int* global_atomic_counter, int* atomic_counter_per_node,
                                 int64_t* next_clean, int num_next_clean_int, int64_t* next_clean_node_tokens, int num_next_clean_node_tokens,
                                 int num_combined_tokens, int hidden, int num_max_dispatch_tokens_per_rank,
                                 int num_topk, int num_experts, int rank, int num_ranks, volatile uint32_t* curr_xdp_reg,
                                 void** nvl_buffer_ptrs, int low_latency_buffer_idx, size_t signaling_buffer_bytes_aligned,
                                 size_t send_buffer_bytes, size_t send_buffer_stride, size_t recv_buffer_stride,
                                 void* workspace, int num_device_sms, int num_sms, hipStream_t stream,
                                 int phases) {

    constexpr int kNumMaxTopk = 16;
    constexpr int kNumMaxExperts = 896;
    // Check workspace
    auto atomic_clean_flag = reinterpret_cast<int*>(workspace);
    EP_HOST_ASSERT(num_ranks >= NUM_MAX_NVL_PEERS and num_ranks % NUM_MAX_NVL_PEERS == 0);
    EP_HOST_ASSERT((1 + num_experts) * sizeof(int) <= NUM_WORKSPACE_BYTES);
    // EP_HOST_ASSERT(sizeof(int) <= NUM_WORKSPACE_BYTES);
    EP_HOST_ASSERT(num_topk <= kNumMaxTopk);
    EP_HOST_ASSERT(num_experts <= kNumMaxExperts);
    EP_HOST_ASSERT(num_experts / num_ranks <= 64);
    if constexpr (kUseSBO) {
        EP_HOST_ASSERT(packed_recv_count != nullptr and comp_signal != nullptr);
        EP_HOST_ASSERT(block_m > 0 and threshold > 0);
        EP_HOST_ASSERT(num_sms >= 3 and num_sms <= num_device_sms);
    }
    int num_warp_groups = 4, num_warps_per_group = 4, num_warps = 16;
    if constexpr (not kUseSBO) {
        // In non-SBO combine mode, all available CUs are used.
        num_sms = num_device_sms;
    }

    int magic = call_nums;
    #ifdef DEEPEP_DEVICE_DEBUG
    call_nums++;
    if (magic > 0) {
        printf("rank %d ll_layered_opt combine launch config num_sms %d num_warps %d, num_tokens %d (num_max_dispatch_tokens_per_rank %d) num_experts %d num_ranks %d num_topk %d hidden %d magic %d\n",
            rank, num_sms, num_warps, num_combined_tokens, num_max_dispatch_tokens_per_rank, num_experts, num_ranks, num_topk, hidden, magic);
            fflush(stdout);
    }
    #endif

    #define COMBINE_LAUNCH_CASE(hidden) { \
    auto combine_func = combine_ll_layered_opt<kUseSBO, hidden, kNumMaxTopk, kNumMaxExperts>; \
    LAUNCH_KERNEL_NON_COOPERATIVE(&cfg, combine_func, \
        combined_x, \
        rdma_recv_x, rdma_recv_flag, rdma_node_recv_flag, rdma_send_x, \
        x, topk_idx, topk_weights, node_topk_froward_rank_mask, node_tokens, src_info, weight_info, layout_range, \
        packed_recv_count, comp_signal, block_m, threshold, \
        global_atomic_counter, \
        recv_token_unique_counter, \
        recv_token_meta, \
        next_clean, num_next_clean_int, next_clean_node_tokens, num_next_clean_node_tokens, magic,\
        atomic_clean_flag, \
        atomic_counter_per_node, \
        num_combined_tokens, hidden, num_topk, \
        num_max_dispatch_tokens_per_rank, \
        num_experts, rank, num_ranks, curr_xdp_reg, \
        nvl_buffer_ptrs, low_latency_buffer_idx, signaling_buffer_bytes_aligned, send_buffer_bytes, send_buffer_stride, recv_buffer_stride, \
        num_warp_groups, num_warps_per_group, \
        phases); } break

    SETUP_LAUNCH_CONFIG(num_sms, num_warps * kWarpSize, stream);
    SWITCH_HIDDEN(COMBINE_LAUNCH_CASE);
    #undef COMBINE_LAUNCH_CASE
}

void combine_ll_layered_opt(void* combined_x,
                            void* rdma_recv_x, int64_t* rdma_recv_flag, int64_t* rdma_node_recv_flag, void* rdma_send_x,
                            const void* x, const int64_t* topk_idx, const float* topk_weights, const uint32_t* node_topk_froward_rank_mask, int* node_tokens,
                            const int64_t* src_info, const float* weight_info, int* recv_token_unique_counter, int64_t* recv_token_meta,
                            const int64_t* layout_range,
                            int* global_atomic_counter, int* atomic_counter_per_node,
                            int64_t* next_clean, int num_next_clean_int, int64_t* next_clean_node_tokens, int num_next_clean_node_tokens,
                            int num_combined_tokens, int hidden, int num_max_dispatch_tokens_per_rank,
                            int num_topk, int num_experts, int rank, int num_ranks, volatile uint32_t* curr_xdp_reg,
                            void** nvl_buffer_ptrs, int low_latency_buffer_idx, size_t signaling_buffer_bytes_aligned,
                            size_t send_buffer_bytes, size_t send_buffer_stride, size_t recv_buffer_stride,
                            void* workspace, int num_device_sms, int num_sms, hipStream_t stream,
                            int phases) {
    combine_ll_layered_opt_impl<false>(combined_x, rdma_recv_x, rdma_recv_flag, rdma_node_recv_flag, rdma_send_x,
                                       x, topk_idx, topk_weights, node_topk_froward_rank_mask, node_tokens,
                                       src_info, weight_info, recv_token_unique_counter, recv_token_meta, layout_range,
                                       nullptr, nullptr, 0, 0,
                                       global_atomic_counter, atomic_counter_per_node,
                                       next_clean, num_next_clean_int, next_clean_node_tokens, num_next_clean_node_tokens,
                                       num_combined_tokens, hidden, num_max_dispatch_tokens_per_rank,
                                       num_topk, num_experts, rank, num_ranks, curr_xdp_reg,
                                       nvl_buffer_ptrs, low_latency_buffer_idx, signaling_buffer_bytes_aligned,
                                       send_buffer_bytes, send_buffer_stride, recv_buffer_stride,
                                       workspace, num_device_sms, num_sms, stream, phases);
}

void combine_ll_layered_opt_sbo(void* combined_x,
                                void* rdma_recv_x, int64_t* rdma_recv_flag, int64_t* rdma_node_recv_flag, void* rdma_send_x,
                                const void* x, const int64_t* topk_idx, const float* topk_weights, const uint32_t* node_topk_froward_rank_mask, int* node_tokens,
                                const int64_t* src_info, const float* weight_info, int* recv_token_unique_counter, int64_t* recv_token_meta,
                                const int64_t* layout_range,
                                const int* packed_recv_count, const int* comp_signal, int block_m, int threshold,
                                int* global_atomic_counter, int* atomic_counter_per_node,
                                int64_t* next_clean, int num_next_clean_int, int64_t* next_clean_node_tokens, int num_next_clean_node_tokens,
                                int num_combined_tokens, int hidden, int num_max_dispatch_tokens_per_rank,
                                int num_topk, int num_experts, int rank, int num_ranks, volatile uint32_t* curr_xdp_reg,
                                void** nvl_buffer_ptrs, int low_latency_buffer_idx, size_t signaling_buffer_bytes_aligned,
                                size_t send_buffer_bytes, size_t send_buffer_stride, size_t recv_buffer_stride,
                                void* workspace, int num_device_sms, int num_sms, hipStream_t stream,
                                int phases) {
    combine_ll_layered_opt_impl<true>(combined_x, rdma_recv_x, rdma_recv_flag, rdma_node_recv_flag, rdma_send_x,
                                      x, topk_idx, topk_weights, node_topk_froward_rank_mask, node_tokens,
                                      src_info, weight_info, recv_token_unique_counter, recv_token_meta, layout_range,
                                      packed_recv_count, comp_signal, block_m, threshold,
                                      global_atomic_counter, atomic_counter_per_node,
                                      next_clean, num_next_clean_int, next_clean_node_tokens, num_next_clean_node_tokens,
                                      num_combined_tokens, hidden, num_max_dispatch_tokens_per_rank,
                                      num_topk, num_experts, rank, num_ranks, curr_xdp_reg,
                                      nvl_buffer_ptrs, low_latency_buffer_idx, signaling_buffer_bytes_aligned,
                                      send_buffer_bytes, send_buffer_stride, recv_buffer_stride,
                                      workspace, num_device_sms, num_sms, stream, phases);
}

} // namespace internode_ll

} // namespace deep_ep
