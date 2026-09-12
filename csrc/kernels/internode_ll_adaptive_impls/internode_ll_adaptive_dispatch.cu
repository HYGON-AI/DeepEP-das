// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "internode_ll_adaptive_plan.cuh"
#include "layered_transfer_model.cuh"

namespace deep_ep {
namespace internode_ll {
namespace layered_adaptive_detail {

constexpr int kDispatchPlanThreads = 256;

__global__ __launch_bounds__(kDispatchPlanThreads, 1) void dispatch_ll_layered_adaptive_plan(
        void* workspace, const int64_t* topk_idx, int num_tokens, int num_topk,
        int num_experts, int num_sms, int num_max_dispatch_tokens_per_rank,
        int nodes_nums, int local_node,
        uint32_t dispatch_compact_record_limit) {
    const int thread_id = static_cast<int>(threadIdx.x);
    const int lane_id = thread_id % kWarpSize;
    const int warp_id = thread_id / kWarpSize;
    constexpr int kPlanWarps = kDispatchPlanThreads / kWarpSize;
    EP_STATIC_ASSERT(kDispatchPlanThreads % kWarpSize == 0,
                     "Plan threads must contain whole waves");
    const auto plan = dispatch_compact_plan_view(
        workspace, num_experts, num_sms, num_max_dispatch_tokens_per_rank);

    if (thread_id < NUM_MAX_NODES) {
        plan.peer_record_counts[thread_id] = 0;
        plan.recv_record_counts[thread_id] = 0;
        plan.peer_layout_modes[thread_id] =
            static_cast<int>(LayeredPeerLayoutMode::kDense);
        plan.recv_layout_modes[thread_id] =
            static_cast<int>(LayeredPeerLayoutMode::kDense);
    }
    const int num_local_node_experts = num_experts / nodes_nums;
    for (int token = thread_id; token < num_tokens; token += blockDim.x) {
        uint32_t token_node_mask = 0;
        #pragma unroll
        for (int topk_slot = 0; topk_slot < num_topk; ++topk_slot) {
            const int expert = static_cast<int>(
                __ldg(topk_idx + token * num_topk + topk_slot));
            if (expert >= 0)
                token_node_mask |= 1U << (expert / num_local_node_experts);
        }
        plan.token_node_masks[token] = token_node_mask;
    }
    __syncthreads();

    // Count first, then materialize deterministic prefix slots only for peers
    // that actually select Compact. Dense peers never consume token slots.
    for (int node = warp_id; node < nodes_nums; node += kPlanWarps) {
        int count = 0;
        for (int base = 0; base < num_tokens; base += kWarpSize) {
            const int token = base + lane_id;
            const bool selected = token < num_tokens && node != local_node &&
                (__ldg(plan.token_node_masks + token) & (1U << node));
            count += __popcll(__ballot(selected));
        }

        int compact_flag = 0;
        if (lane_id == 0) {
            const bool use_compact = node != local_node &&
                count > 0 &&
                static_cast<uint32_t>(count) <=
                    dispatch_compact_record_limit;
            compact_flag = use_compact ? 1 : 0;
            plan.peer_record_counts[node] = count;
            plan.peer_layout_modes[node] = static_cast<int>(
                use_compact ? LayeredPeerLayoutMode::kCompact
                            : LayeredPeerLayoutMode::kDense);
        }
        compact_flag = __shfl(compact_flag, 0);

        int slotted_count = 0;
        if (compact_flag != 0) {
            for (int base = 0; base < num_tokens; base += kWarpSize) {
                const int token = base + lane_id;
                const bool selected = token < num_tokens && node != local_node &&
                    (__ldg(plan.token_node_masks + token) & (1U << node));
                const uint64_t selected_lanes = __ballot(selected);
                const int slot = slotted_count + __popcll(
                    selected_lanes & ((uint64_t{1} << lane_id) - 1));
                if (token < num_tokens) {
                    plan.token_node_slots[
                        node * num_max_dispatch_tokens_per_rank + token] =
                        selected ? slot : -1;
                }
                slotted_count += __popcll(selected_lanes);
            }
        }
    }
    __syncthreads();

    if (thread_id == 0) {
        bool any_compact = false;
        for (int node = 0; node < nodes_nums; ++node) {
            any_compact |= plan.peer_layout_modes[node] == static_cast<int>(
                LayeredPeerLayoutMode::kCompact);
        }
        *plan.compact_mode = any_compact;
        st_na_release(plan.plan_ready, 1);
    }
}

template <typename dtype_t>
__host__ __device__ dtype_t ceil_div(dtype_t a, dtype_t b) {
    return (a + b - 1) / b;
}

struct LayeredOptLaunchConfig {
    int num_sms;
    int num_warp_groups;
    int num_warps_per_group;
    int num_warps;
};

inline LayeredOptLaunchConfig get_layered_opt_launch_config(int num_experts, int num_ranks,
                                                            int num_device_sms, int preferred_min_num_sms,
                                                            int max_num_sms, int min_num_warps,
                                                            int max_num_warps = 16) {
    EP_HOST_ASSERT(num_experts > 0);
    EP_HOST_ASSERT(num_ranks % NUM_MAX_NVL_PEERS == 0);
    const int nodes_nums = num_ranks / NUM_MAX_NVL_PEERS;
    EP_HOST_ASSERT(nodes_nums > 0);
    EP_HOST_ASSERT(num_experts % nodes_nums == 0);
    EP_HOST_ASSERT(num_device_sms > 0 and preferred_min_num_sms > 0 and
                   max_num_sms >= preferred_min_num_sms);
    EP_HOST_ASSERT(min_num_warps > 0 and min_num_warps <= max_num_warps);

    const int num_local_node_experts = num_experts / nodes_nums;
    const int upper_num_sms = num_device_sms < max_num_sms ? num_device_sms : max_num_sms;
    for (int effective_num_sms = upper_num_sms;
         effective_num_sms >= preferred_min_num_sms; --effective_num_sms) {
        if (num_experts % effective_num_sms != 0 or effective_num_sms % nodes_nums != 0)
            continue;
        const int num_warp_groups = num_experts / effective_num_sms;
        const int num_warps_per_group = num_warp_groups == 0 ? 0 : max_num_warps / num_warp_groups;
        const int num_warps = num_warp_groups * num_warps_per_group;
        if (num_warps_per_group > 0 and
            num_local_node_experts % num_warp_groups == 0 and
            min_num_warps <= num_warps and num_warps >= nodes_nums) { // If num_warps is less than nodes_nums, the first warp of a different block can also be used to initiate an IBGDA task.
            return {effective_num_sms, num_warp_groups, num_warps_per_group, num_warps};
        }
    }

    if (nodes_nums == 1) {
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
        // Multi-node layered kernels require an exact expert mapping per node.
        // Keep that constraint, but allow fewer SMs when top-k needs more warps.
        const int fallback_upper_num_sms =
            upper_num_sms < preferred_min_num_sms ? upper_num_sms : preferred_min_num_sms - 1;
        for (int effective_num_sms = fallback_upper_num_sms;
             effective_num_sms > 0; --effective_num_sms) {
            if (num_experts % effective_num_sms != 0 or effective_num_sms % nodes_nums != 0)
                continue;
            const int num_warp_groups = num_experts / effective_num_sms;
            const int num_warps_per_group =
                num_warp_groups == 0 ? 0 : max_num_warps / num_warp_groups;
            const int num_warps = num_warp_groups * num_warps_per_group;
            if (num_warps_per_group > 0 and
                num_local_node_experts % num_warp_groups == 0 and
                min_num_warps <= num_warps and num_warps >= nodes_nums) {
                return {effective_num_sms, num_warp_groups, num_warps_per_group, num_warps};
            }
        }
    }

    EP_HOST_ASSERT(false and "Unsupported layered opt expert layout");
    return {1, 1, max_num_warps, max_num_warps};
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

} // namespace layered_adaptive_detail
} // namespace internode_ll
} // namespace deep_ep

namespace deep_ep {
namespace internode_ll {

using layered_adaptive_detail::get_nvl_buffer_p2p_ptr;
using layered_adaptive_detail::grid_barrier;
using layered_adaptive_detail::ceil_div;
using layered_adaptive_detail::LayeredOptLaunchConfig;
using layered_adaptive_detail::get_layered_opt_launch_config;
using layered_adaptive_detail::internode_ll_putmem_nbi;
using layered_adaptive_detail::internode_ll_long_atomic_add;
using layered_adaptive_detail::internode_ll_long_atomic_add_thread;
using layered_adaptive_detail::pack_quantized_values;
using layered_adaptive_detail::DispatchCompactPlanView;
using layered_adaptive_detail::dispatch_compact_plan_view;

void report_dispatch_adaptive_plan(
        void* workspace, int num_experts, int num_sms,
        int num_max_dispatch_tokens_per_rank, int rank, int num_nodes,
        hipStream_t stream) {
    const auto plan = dispatch_compact_plan_view(
        workspace, num_experts, num_sms,
        num_max_dispatch_tokens_per_rank);
    std::vector<int> counts(num_nodes), modes(num_nodes);
    CUDA_CHECK(hipMemcpyAsync(
        counts.data(), plan.peer_record_counts, num_nodes * sizeof(int),
        hipMemcpyDeviceToHost, stream));
    CUDA_CHECK(hipMemcpyAsync(
        modes.data(), plan.peer_layout_modes, num_nodes * sizeof(int),
        hipMemcpyDeviceToHost, stream));
    CUDA_CHECK(hipStreamSynchronize(stream));
    std::string line = "DEEPEP_LL_PEER_LAYOUT stage=dispatch rank=" +
        std::to_string(rank) + " counts=";
    for (int node = 0; node < num_nodes; ++node)
        line += (node == 0 ? "" : ",") + std::to_string(counts[node]);
    line += " modes=";
    for (int node = 0; node < num_nodes; ++node)
        line += (node == 0 ? "" : ",") + std::to_string(modes[node]);
    std::fprintf(stderr, "%s\n", line.c_str());
    std::fflush(stderr);
}

float measure_layered_plan(
        int rank, int num_ranks, int num_device_sms, hipStream_t stream) {
    constexpr int kCalibrationTokens = 128;
    constexpr int kCalibrationTopk = NUM_MAX_NVL_PEERS;
    constexpr int kCalibrationWarmups = 3;
    constexpr int kCalibrationRepeats = 9;
    const int num_nodes = num_ranks / NUM_MAX_NVL_PEERS;
    if (num_ranks <= NUM_MAX_NVL_PEERS ||
            num_ranks % NUM_MAX_NVL_PEERS != 0 ||
            num_nodes > NUM_MAX_NODES || num_device_sms <= 0)
        return 0.0f;

    const int num_experts = num_nodes * kCalibrationTopk;
    const size_t topk_bytes =
        static_cast<size_t>(kCalibrationTokens) * kCalibrationTopk *
        sizeof(int64_t);
    const int local_node = rank / NUM_MAX_NVL_PEERS;
    std::vector<int64_t> host_topk(
        static_cast<size_t>(kCalibrationTokens) * kCalibrationTopk);
    for (int token = 0; token < kCalibrationTokens; ++token) {
        int slot = 0;
        if (token < kCalibrationTokens / 4) {
            for (int node = 0; node < num_nodes; ++node) {
                if (node != local_node) {
                    host_topk[token * kCalibrationTopk + slot] =
                        node * kCalibrationTopk +
                        (token + slot) % kCalibrationTopk;
                    ++slot;
                }
            }
        }
        while (slot < kCalibrationTopk) {
            host_topk[token * kCalibrationTopk + slot] =
                local_node * kCalibrationTopk +
                (token + slot) % kCalibrationTopk;
            ++slot;
        }
    }

    int64_t* calibration_topk = nullptr;
    void* calibration_workspace = nullptr;
    CUDA_CHECK(hipMalloc(
        reinterpret_cast<void**>(&calibration_topk), topk_bytes));
    CUDA_CHECK(hipMalloc(&calibration_workspace, NUM_WORKSPACE_BYTES));
    CUDA_CHECK(hipMemcpyAsync(
        calibration_topk, host_topk.data(), topk_bytes,
        hipMemcpyHostToDevice, stream));
    CUDA_CHECK(hipMemsetAsync(
        calibration_workspace, 0, NUM_WORKSPACE_BYTES, stream));
    CUDA_CHECK(hipStreamSynchronize(stream));

    hipEvent_t begin = nullptr;
    hipEvent_t end = nullptr;
    CUDA_CHECK(hipEventCreate(&begin));
    CUDA_CHECK(hipEventCreate(&end));
    std::vector<float> samples;
    samples.reserve(kCalibrationRepeats);
    for (int iteration = 0;
         iteration < kCalibrationWarmups + kCalibrationRepeats;
         ++iteration) {
        CUDA_CHECK(hipEventRecord(begin, stream));
        SETUP_LAUNCH_CONFIG(
            1, layered_adaptive_detail::kDispatchPlanThreads, stream);
        LAUNCH_KERNEL_NON_COOPERATIVE(
            &cfg,
            layered_adaptive_detail::dispatch_ll_layered_adaptive_plan,
            calibration_workspace, calibration_topk,
            kCalibrationTokens, kCalibrationTopk, num_experts,
            num_device_sms, kCalibrationTokens, num_nodes, local_node,
            static_cast<uint32_t>(kCalibrationTokens - 1));
        CUDA_CHECK(hipEventRecord(end, stream));
        CUDA_CHECK(hipEventSynchronize(end));
        float elapsed_ms = 0.0f;
        CUDA_CHECK(hipEventElapsedTime(&elapsed_ms, begin, end));
        if (iteration >= kCalibrationWarmups)
            samples.push_back(elapsed_ms * 1000.0f);
    }
    CUDA_CHECK(hipEventDestroy(begin));
    CUDA_CHECK(hipEventDestroy(end));
    CUDA_CHECK(hipFree(calibration_topk));
    CUDA_CHECK(hipFree(calibration_workspace));
    std::sort(samples.begin(), samples.end());
    return samples.empty() ? 0.0f : samples[samples.size() / 2];
}

__device__ __attribute__((noinline)) void dispatch_adaptive_recv_header_lane0_device(
        int64_t* rdma_node_recv_flag, int* node_tokens,
        int* recv_layout_modes, int* recv_record_counts, int num_tokens,
        int low_latency_buffer_idx) {
    const int peer_node = static_cast<int>(threadIdx.x) / kWarpSize;
    int64_t notify_value = 0;
    while ((notify_value = ld_volatile_global(
                rdma_node_recv_flag + peer_node)) == 0) {
        __builtin_amdgcn_s_sleep(NUM_WAIT_CYCLES_TIMES_64);
    }

    EP_DEVICE_ASSERT(
        layered_adaptive_detail::is_valid_layered_peer_wire_header(
            static_cast<uint64_t>(notify_value),
            static_cast<uint32_t>(low_latency_buffer_idx)));
    const auto wire_header =
        layered_adaptive_detail::decode_layered_peer_wire_header(
            static_cast<uint64_t>(notify_value));
    const int physical_record_count =
        static_cast<int>(wire_header.record_count);
    const bool incoming_compact =
        wire_header.layout_mode ==
        layered_adaptive_detail::LayeredPeerLayoutMode::kCompact;
    {
        st_na_release(recv_layout_modes + peer_node,
                      static_cast<int>(wire_header.layout_mode));
        if (incoming_compact) {
            st_na_release(recv_record_counts + peer_node,
                          physical_record_count);
            st_na_release(node_tokens + peer_node, num_tokens);
        } else {
            st_na_release(node_tokens + peer_node, physical_record_count);
        }
    }
}

template <int kHidden, int kQuantType, int kQuantGroupSize>
__device__ __forceinline__ void dispatch_pack_dense_token_device(
        void* rdma_x, const void* x, const int64_t* topk_idx,
        const float* topk_weights, int token_idx, int num_tokens,
        int num_topk, int num_threads,
        bool fp8_round_scale, float* channel_amaxf, void* workspace,
        int num_experts, int num_sms,
        int num_max_dispatch_tokens_per_rank, int nodes_nums, int local_node,
        bool compact_enabled, int* compact_slots, int* compact_counts) {
    const int thread_id = static_cast<int>(threadIdx.x);
    const int warp_id = thread_id / kWarpSize;
    const int lane_id = get_lane_id();
    constexpr bool kUseQuant8Bit = kQuantType > 0;
    constexpr int kNumPerChannels = QUANTIZATION_GROUPSIZE;
    constexpr int kNumScales = kHidden / kNumPerChannels;
    constexpr int kNumElemsPerRead = sizeof(int4) / sizeof(hip_bfloat16);
    constexpr int kNumThreadPerGroup =
        QUANTIZATION_GROUPSIZE / kNumElemsPerRead;
    using vec_t = std::conditional_t<kUseQuant8Bit, int2, int4>;
    const size_t hidden_bytes = kHidden *
        (kUseQuant8Bit ? sizeof(__hip_fp8_storage_t) : sizeof(hip_bfloat16));
    const size_t hidden_bf16_int4 = kHidden / kNumElemsPerRead;
    const size_t num_bytes_per_msg = sizeof(int4) +
        (kUseQuant8Bit
             ? kHidden + (kQuantGroupSize == 0 ? 4 : kNumScales) *
                   sizeof(float)
             : kHidden * sizeof(hip_bfloat16));
    const auto x_int4 = reinterpret_cast<const int4*>(x) +
        token_idx * hidden_bf16_int4;
    const auto rdma_x_src_idx = reinterpret_cast<int*>(
        reinterpret_cast<uint8_t*>(rdma_x) + token_idx * num_bytes_per_msg);
    const auto rdma_x_vec = reinterpret_cast<vec_t*>(
        reinterpret_cast<uint8_t*>(rdma_x_src_idx) + sizeof(int4));
    const auto rdma_x_scales = reinterpret_cast<float*>(
        reinterpret_cast<uint8_t*>(rdma_x_vec) + hidden_bytes);
    const auto rdma_x_topk = reinterpret_cast<int64_t*>(
        reinterpret_cast<uint8_t*>(rdma_x) + num_tokens * num_bytes_per_msg +
        token_idx * num_topk * sizeof(int64_t));
    const auto rdma_x_topk_weights = reinterpret_cast<float*>(
        reinterpret_cast<uint8_t*>(rdma_x) + num_tokens * num_bytes_per_msg +
        num_tokens * num_topk * sizeof(int64_t) +
        token_idx * num_topk * sizeof(float));
    const size_t dense_capacity_bytes =
        num_max_dispatch_tokens_per_rank *
        (sizeof(int4) +
         std::max(kHidden * sizeof(hip_bfloat16),
                  kHidden + kNumScales * sizeof(float)) +
         num_topk * (sizeof(int64_t) + sizeof(float)));
    auto compact_peer_slabs = reinterpret_cast<uint8_t*>(rdma_x) +
        dense_capacity_bytes;

    {
        if (thread_id < nodes_nums) {
            const int node = thread_id;
            int slot = -1;
            int count = 0;
            if (compact_enabled && node != local_node) {
                const auto plan =
                    layered_adaptive_detail::dispatch_compact_plan_view(
                            workspace, num_experts, num_sms,
                            num_max_dispatch_tokens_per_rank);
                const uint32_t demand_mask =
                    __ldg(plan.token_node_masks + token_idx);
                bool selected = (demand_mask & (1U << node)) != 0;
                {
                    selected = selected &&
                        __ldg(plan.peer_layout_modes + node) ==
                            static_cast<int>(layered_adaptive_detail::
                                                 LayeredPeerLayoutMode::kCompact);
                }
                if (selected) {
                    slot = __ldg(
                        plan.token_node_slots +
                        node * num_max_dispatch_tokens_per_rank + token_idx);
                    count = __ldg(plan.peer_record_counts + node);
                }
            }
            compact_slots[node] = slot;
            compact_counts[node] = count;
        }
        __syncthreads();
    }

    if (warp_id == 0) {
        const int dst_expert_idx = lane_id < num_topk
            ? static_cast<int>(
                  __ldg(topk_idx + token_idx * num_topk + lane_id))
            : -1;
        {
            if (lane_id < num_topk)
                rdma_x_topk[lane_id] = dst_expert_idx;
        }
        {
            if (lane_id < num_topk) {
                for (int node = 0; node < nodes_nums; ++node) {
                    const int slot = compact_slots[node];
                    if (slot < 0)
                        continue;
                    const int count = compact_counts[node];
                    auto peer_base = compact_peer_slabs +
                        node * dense_capacity_bytes;
                    auto compact_topk = reinterpret_cast<int64_t*>(
                        peer_base + count * num_bytes_per_msg +
                        slot * num_topk * sizeof(int64_t));
                    compact_topk[lane_id] = dst_expert_idx;
                }
            }
        }

    }
    if (warp_id == 1 && lane_id < num_topk) {
        const float weight = __ldg(
            topk_weights + token_idx * num_topk + lane_id);
        {
rdma_x_topk_weights[lane_id] = weight;
}
        {
            for (int node = 0; node < nodes_nums; ++node) {
                const int slot = compact_slots[node];
                if (slot < 0)
                    continue;
                const int count = compact_counts[node];
                auto peer_base = compact_peer_slabs +
                    node * dense_capacity_bytes;
                auto compact_weights = reinterpret_cast<float*>(
                    peer_base + count * num_bytes_per_msg +
                    count * num_topk * sizeof(int64_t) +
                    slot * num_topk * sizeof(float));
                compact_weights[lane_id] = weight;
            }
        }
    }
    if (thread_id == 2 * kWarpSize) {
        *rdma_x_src_idx = token_idx;
        {
            for (int node = 0; node < nodes_nums; ++node) {
                const int slot = compact_slots[node];
                if (slot < 0)
                    continue;
                auto peer_base = compact_peer_slabs +
                    node * dense_capacity_bytes;
                *reinterpret_cast<int*>(
                    peer_base + slot * num_bytes_per_msg) = token_idx;
            }
        }
    }

    if constexpr (kUseQuant8Bit && kQuantGroupSize == 0) {
        if (thread_id < kNumScales)
            channel_amaxf[thread_id] = 0.0f;
        __syncthreads();
    }

    #pragma unroll
    for (int i = thread_id; i < hidden_bf16_int4; i += num_threads) {
        auto int4_value = __ldg(x_int4 + i);
        if constexpr (kUseQuant8Bit) {
            auto bf16_values = reinterpret_cast<hip_bfloat16*>(&int4_value);
            float fp32_values[kNumElemsPerRead];
            float amax = 0.0f, scale, scale_inv;
            #pragma unroll
            for (int j = 0; j < kNumElemsPerRead; ++j) {
                fp32_values[j] = static_cast<float>(bf16_values[j]);
                amax = fmaxf(amax, fabsf(fp32_values[j]));
            }
            amax = warp_reduce_max<kNumThreadPerGroup>(amax);
            const int scale_offset =
                i * kNumElemsPerRead / QUANTIZATION_GROUPSIZE;
            if constexpr (kQuantGroupSize == 0) {
                channel_amaxf[scale_offset] =
                    fmaxf(amax, channel_amaxf[scale_offset]);
            } else {
                calculate_quant8bit_scales<kQuantType>(
                    amax, scale, scale_inv, fp8_round_scale);
                if (lane_id % kNumThreadPerGroup == 0)
                    rdma_x_scales[scale_offset] = scale_inv;
                vec_t packed_value;
                pack_quantized_values<kQuantType, kNumElemsPerRead>(
                    fp32_values, scale, packed_value);
                rdma_x_vec[i] = packed_value;
                {
                    for (int node = 0; node < nodes_nums; ++node) {
                        const int slot = compact_slots[node];
                        if (slot < 0)
                            continue;
                        auto peer_base = compact_peer_slabs +
                            node * dense_capacity_bytes;
                        auto compact_vec = reinterpret_cast<vec_t*>(
                            peer_base + slot * num_bytes_per_msg +
                            sizeof(int4));
                        compact_vec[i] = packed_value;
                        if (lane_id % kNumThreadPerGroup == 0) {
                            auto compact_scales = reinterpret_cast<float*>(
                                peer_base + slot * num_bytes_per_msg +
                                sizeof(int4) + hidden_bytes);
                            compact_scales[scale_offset] = scale_inv;
                        }
                    }
                }
            }
        } else {
            const vec_t packed_value = *reinterpret_cast<vec_t*>(&int4_value);
            rdma_x_vec[i] = packed_value;
            {
                for (int node = 0; node < nodes_nums; ++node) {
                    const int slot = compact_slots[node];
                    if (slot < 0)
                        continue;
                    auto peer_base = compact_peer_slabs +
                        node * dense_capacity_bytes;
                    auto compact_vec = reinterpret_cast<vec_t*>(
                        peer_base + slot * num_bytes_per_msg + sizeof(int4));
                    compact_vec[i] = packed_value;
                }
            }
        }
    }
    __syncthreads();

    if constexpr (kUseQuant8Bit && kQuantGroupSize == 0) {
        for (int s = 0; s < kNumScales; s += kWarpSize) {
            const int src_idx = s + lane_id;
            float tmp_amaxf =
                src_idx < kNumScales ? channel_amaxf[src_idx] : 0.0f;
            tmp_amaxf = warp_reduce_max<kWarpSize>(tmp_amaxf);
            channel_amaxf[0] = fmaxf(tmp_amaxf, channel_amaxf[0]);
            __syncthreads();
        }
        float scale, scale_inv;
        calculate_quant8bit_scales<kQuantType>(
            channel_amaxf[0], scale, scale_inv, fp8_round_scale);
        if (thread_id == 0) {
            rdma_x_scales[0] = scale_inv;
            {
                for (int node = 0; node < nodes_nums; ++node) {
                    const int slot = compact_slots[node];
                    if (slot < 0)
                        continue;
                    auto peer_base = compact_peer_slabs +
                        node * dense_capacity_bytes;
                    auto compact_scales = reinterpret_cast<float*>(
                        peer_base + slot * num_bytes_per_msg + sizeof(int4) +
                        hidden_bytes);
                    compact_scales[0] = scale_inv;
                }
            }
        }
        for (int i = thread_id; i < hidden_bf16_int4; i += num_threads) {
            auto int4_value = __ldg(x_int4 + i);
            auto bf16_values = reinterpret_cast<hip_bfloat16*>(&int4_value);
            vec_t packed_value;
            pack_quantized_values<kQuantType, kNumElemsPerRead>(
                bf16_values, scale, packed_value);
            rdma_x_vec[i] = packed_value;
            {
                for (int node = 0; node < nodes_nums; ++node) {
                    const int slot = compact_slots[node];
                    if (slot < 0)
                        continue;
                    auto peer_base = compact_peer_slabs +
                        node * dense_capacity_bytes;
                    auto compact_vec = reinterpret_cast<vec_t*>(
                        peer_base + slot * num_bytes_per_msg + sizeof(int4));
                    compact_vec[i] = packed_value;
                }
            }
        }
        __syncthreads();
    }
}

__device__ __attribute__((noinline)) void
dispatch_overlap_wave_classifier_device(
        void* workspace, const int64_t* topk_idx, int num_tokens,
        int num_topk, int num_experts, int num_sms,
        int num_max_dispatch_tokens_per_rank, int nodes_nums, int local_node,
        uint64_t compact_record_mask) {
    const int lane_id = get_lane_id();
    const auto plan = dispatch_compact_plan_view(
        workspace, num_experts, num_sms,
        num_max_dispatch_tokens_per_rank);
    if (lane_id == 0)
        st_na_release(plan.plan_ready, 0);
    if (lane_id < NUM_MAX_NODES) {
        plan.peer_record_counts[lane_id] = 0;
        plan.recv_record_counts[lane_id] = 0;
        plan.peer_layout_modes[lane_id] = static_cast<int>(
            layered_adaptive_detail::LayeredPeerLayoutMode::kDense);
        plan.recv_layout_modes[lane_id] = static_cast<int>(
            layered_adaptive_detail::LayeredPeerLayoutMode::kDense);
    }
    const int token = lane_id;
    const int num_local_node_experts = num_experts / nodes_nums;
    uint32_t token_node_mask = 0;
    const uint32_t full_node_mask = (1U << nodes_nums) - 1;
    if (token < num_tokens) {
        #pragma unroll
        for (int topk_slot = 0; topk_slot < num_topk; ++topk_slot) {
            if (token_node_mask == full_node_mask)
                break;
            const int expert = static_cast<int>(
                __ldg(topk_idx + token * num_topk + topk_slot));
            if (expert >= 0)
                token_node_mask |=
                    1U << (expert / num_local_node_experts);
        }
        plan.token_node_masks[token] = token_node_mask;
    }
    uint32_t any_compact = 0;
    for (int node = 0; node < nodes_nums; ++node) {
        const bool selected = token < num_tokens && node != local_node &&
            (token_node_mask & (1U << node));
        const uint64_t selected_lanes = __ballot(selected);
        const int count = __popcll(selected_lanes);
        int compact_flag = 0;
        if (lane_id == 0) {
            compact_flag = node != local_node && count > 0 &&
                count < num_tokens && count < kWarpSize &&
                ((compact_record_mask >> count) & 1U);
            plan.peer_record_counts[node] = count;
            plan.peer_layout_modes[node] = static_cast<int>(
                compact_flag != 0
                    ? layered_adaptive_detail::LayeredPeerLayoutMode::kCompact
                    : layered_adaptive_detail::LayeredPeerLayoutMode::kDense);
            any_compact |= static_cast<uint32_t>(compact_flag);
        }
        compact_flag = __shfl(compact_flag, 0);
        if (compact_flag != 0) {
            const int slot = __popcll(
                selected_lanes & ((uint64_t{1} << lane_id) - 1));
            if (token < num_tokens) {
                plan.token_node_slots[
                    node * num_max_dispatch_tokens_per_rank + token] =
                    selected ? slot : -1;
            }
        }
    }
    if (lane_id == 0) {
        *plan.compact_mode = any_compact != 0;
        st_na_release(plan.plan_ready, 1);
    }
}

template <int kHidden, int kQuantType=0, int kQuantGroupSize=0,
          bool kOverlapClassifier=false, int kMinBlocksPerCU=1>
__global__ __launch_bounds__(1024, kMinBlocksPerCU) void
dispatch_ll_layered_adaptive(void* packed_recv_x, void* packed_recv_x_scales,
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
           void* workspace, uint64_t classifier_compact_record_mask,
           bool fp8_round_scale) {
    const auto sm_id = static_cast<int>(blockIdx.x);
    const auto thread_id = static_cast<int>(threadIdx.x);
    const auto warp_id = thread_id / kWarpSize, lane_id = get_lane_id();
    const auto num_sms = static_cast<int>(gridDim.x);
    const auto num_warps = num_warp_groups * num_warps_per_group;
    const auto num_local_experts = num_experts / num_ranks;
    const auto warp_group_id = warp_id / num_warps_per_group;
    const auto sub_warp_id = warp_id % num_warps_per_group;
    const auto responsible_expert_idx = sm_id * num_warp_groups + warp_group_id;
    const auto nodes_nums = num_ranks / NUM_MAX_NVL_PEERS;
    const auto local_node = rank / NUM_MAX_NVL_PEERS;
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
        (kUseQuant8Bit ?
            (kHidden + (kQuantGroupSize == 0 ? 4 : kNumScales) * sizeof(float)) :
            (kHidden * sizeof(hip_bfloat16)));
    const size_t num_int4_per_msg = num_bytes_per_msg / sizeof(int4);
    EP_DEVICE_ASSERT(num_bytes_per_msg % sizeof(int4) == 0);

    const size_t num_bytes_per_dispatch_msg_ll_opt = sizeof(int4) + std::max(kHidden * sizeof(hip_bfloat16), kHidden + num_scales * sizeof(float)); // same as config.hpp
    const auto num_bytes_per_msg_per_rank = num_tokens * num_bytes_per_msg + num_tokens * num_topk * sizeof(int64_t) + num_tokens * num_topk * sizeof(float);
    const auto max_num_bytes_per_msg_per_rank = num_max_dispatch_tokens_per_rank * (num_bytes_per_dispatch_msg_ll_opt + num_topk * sizeof(int64_t) + num_topk * sizeof(float));
    const auto ori_dispatch_recv_bytes = num_experts * num_max_dispatch_tokens_per_rank * num_bytes_per_dispatch_msg_ll_opt;
    // Compact peer slabs follow the original local dense region.  Each slab
    // has dense capacity but only its prefix [0, peer_record_count) is sent.
    const auto compact_peer_slabs = reinterpret_cast<uint8_t*>(rdma_x) +
        max_num_bytes_per_msg_per_rank;
    // Expert counts
    constexpr int kNumMaxWarpGroups = 32;
    __shared__ int shared_num_tokens_sent_per_expert[kNumMaxWarpGroups];
    __shared__ int shared_slot_idx;
    __shared__ float channel_amaxf[kNumScales];
    __shared__ int overlap_compact_enabled;
    __shared__ int direct_compact_slots[NUM_MAX_NODES];
    __shared__ int direct_compact_counts[NUM_MAX_NODES];
    constexpr int kNumElemsPerRead = sizeof(int4) / sizeof(hip_bfloat16);
    constexpr int kNumThreadPerGroup = QUANTIZATION_GROUPSIZE / kNumElemsPerRead;
    EP_DEVICE_ASSERT(kHidden % kNumElemsPerRead == 0);
    EP_STATIC_ASSERT(kNumElemsPerRead * kWarpSize % kNumPerChannels == 0, "Invalid vectorization");
    const auto num_threads = num_warps * kWarpSize;
    const size_t hidden_bf16_int4 = kHidden / kNumElemsPerRead;
    int local_node_expert_begin_idx = (num_local_node_experts) * local_node;
    int local_node_expert_end_idx = (num_local_node_experts) * (local_node + 1) - 1;
    bool compact_enabled = false;
    if constexpr (kOverlapClassifier) {
        const int classifier_sm = num_tokens < num_sms ? num_tokens : 0;
        if (sm_id == classifier_sm && warp_id == 0) {
            dispatch_overlap_wave_classifier_device(
                workspace, topk_idx, num_tokens, num_topk, num_experts,
                num_sms, num_max_dispatch_tokens_per_rank, nodes_nums,
                local_node, classifier_compact_record_mask);
        }
    }
    if constexpr (!kOverlapClassifier) {
        const auto initial_plan =
            layered_adaptive_detail::dispatch_compact_plan_view(
                workspace, num_experts, num_sms,
                num_max_dispatch_tokens_per_rank);
        {
{
compact_enabled = __ldg(initial_plan.compact_mode) != 0;
}
}

    }
    if constexpr (kOverlapClassifier) {
        if (thread_id == 0) {
            const auto ready_plan =
                layered_adaptive_detail::dispatch_compact_plan_view(
                        workspace, num_experts, num_sms,
                        num_max_dispatch_tokens_per_rank);
            while (ld_volatile_global(reinterpret_cast<volatile int*>(
                       ready_plan.plan_ready)) != 1)
                __builtin_amdgcn_s_sleep(NUM_WAIT_CYCLES_TIMES_64);
            overlap_compact_enabled =
                __ldg(ready_plan.compact_mode) != 0;
        }
        __syncthreads();
        compact_enabled = overlap_compact_enabled != 0;
    }
    // Generate Compact records directly from the quantized register value.
    // The Compact path no longer rereads and copies the complete Dense record.
    for (int token_idx = sm_id; token_idx < num_tokens; token_idx += num_sms) {
        dispatch_pack_dense_token_device<kHidden, kQuantType, kQuantGroupSize>(
                rdma_x, x, topk_idx, topk_weights, token_idx, num_tokens,
                num_topk, num_threads,
                fp8_round_scale, channel_amaxf, workspace, num_experts,
                num_sms, num_max_dispatch_tokens_per_rank, nodes_nums,
                local_node, compact_enabled, direct_compact_slots,
                direct_compact_counts);
    }

    if (sm_id == num_sms - 1) {
        #pragma unroll
        for (int i = thread_id; i < num_next_clean_int; i += num_threads)
            next_clean[i] = 0;
    }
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
        const auto dst_rank =
            (warp_id - local_node) * NUM_MAX_NVL_PEERS + rank;
        bool compact_peer = false;
        int peer_record_count = num_tokens;
        {
            const auto send_plan =
                layered_adaptive_detail::dispatch_compact_plan_view(
                        workspace, num_experts, num_sms,
                        num_max_dispatch_tokens_per_rank);
            {
                compact_peer = compact_enabled &&
                    __ldg(send_plan.peer_layout_modes + warp_id) ==
                        static_cast<int>(
                            layered_adaptive_detail::LayeredPeerLayoutMode::kCompact);
            }
            // A Dense peer uses original-token indexing, so its physical span
            // is always num_tokens.  peer_record_counts is only the compact
            // prefix length and must never leak into a Dense wire header.
            if (compact_peer)
                peer_record_count = send_plan.peer_record_counts[warp_id];
        }
        size_t peer_payload_bytes = 0;
        if (peer_record_count != 0) {
            auto src_ptr = reinterpret_cast<int*>(rdma_x);
            size_t peer_bytes = num_bytes_per_msg_per_rank;
            {
                if (compact_peer) {
                    src_ptr = reinterpret_cast<int*>(
                        compact_peer_slabs + warp_id * max_num_bytes_per_msg_per_rank);
                    peer_bytes = peer_record_count * num_bytes_per_msg +
                        peer_record_count * num_topk *
                        (sizeof(int64_t) + sizeof(float));
                }
            }
            peer_payload_bytes = peer_bytes;
            const auto dst_ptr = reinterpret_cast<int*>(
                reinterpret_cast<uint8_t*>(rdma_recv_x) + ori_dispatch_recv_bytes +
                local_node * max_num_bytes_per_msg_per_rank);
            internode_ll_putmem_nbi(
            reinterpret_cast<signed char*>(dst_ptr), reinterpret_cast<signed char*>(src_ptr), num_ranks, dst_rank, warp_id, peer_bytes); // use warp_id qp
        }

        // Waiting for all SMs to finish send token and top-k index to the same rank in in other nodes
        if (lane_id == 0) {
            int64_t* dst_flag_ptr =(rdma_node_recv_flag + local_node);
            const uint64_t notify_value =
                layered_adaptive_detail::encode_layered_peer_wire_header(
                    compact_peer
                        ? layered_adaptive_detail::LayeredPeerLayoutMode::kCompact
                        : layered_adaptive_detail::LayeredPeerLayoutMode::kDense,
                    static_cast<uint32_t>(peer_record_count),
                    static_cast<uint32_t>(peer_payload_bytes),
                    static_cast<uint32_t>(low_latency_buffer_idx));
            internode_ll_long_atomic_add_thread(
                dst_flag_ptr, static_cast<long>(notify_value),
                num_ranks, dst_rank, warp_id); // use warp_id qp

        }
    }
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

    if (sm_id == num_sms - 1 && warp_id < nodes_nums &&
        local_node != warp_id && lane_id == 0) {
        {
            const auto recv_plan =
                layered_adaptive_detail::dispatch_compact_plan_view(
                        workspace, num_experts, num_sms,
                        num_max_dispatch_tokens_per_rank);
            dispatch_adaptive_recv_header_lane0_device(
                rdma_node_recv_flag, node_tokens,
                recv_plan.recv_layout_modes, recv_plan.recv_record_counts,
                num_tokens,
                low_latency_buffer_idx);
        }
    }
    if (sm_id == num_sms - 2) {
        if (thread_id == 0) {
            *recv_token_unique_counter = 0;
        }
        LowLatencyExpertMask* recv_weights_expert_mask = reinterpret_cast<LowLatencyExpertMask*>(packed_recv_src_info + num_local_experts * num_ranks * num_max_dispatch_tokens_per_rank);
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
    grid_barrier(global_atomic_counter, num_sms * 2, true, 1, magic, rank,
                 num_tokens, num_max_dispatch_tokens_per_rank, num_experts,
                 num_ranks, num_topk, kHidden);
    // Once the rdma_node_recv_flag is received, cross-node tasks begin to be processed.
    // TODO: blocks are split when the number of nodes is too large.
    // For two-node tasks, no splitting is needed.
    {
        // loop node
        for (int node_loop = 0; node_loop < nodes_nums; ++node_loop) {
            const auto node = node_loop;
            if (node == local_node) continue;
            int process_tokens = __ldg(node_tokens + node);
            {
                const auto recv_plan =
                    layered_adaptive_detail::dispatch_compact_plan_view(
                            workspace, num_experts, num_sms,
                            num_max_dispatch_tokens_per_rank);
                const bool incoming_compact = __ldg(
                    recv_plan.recv_layout_modes + node) ==
                    static_cast<int>(
                        layered_adaptive_detail::LayeredPeerLayoutMode::kCompact);
                if (incoming_compact)
                    process_tokens = __ldg(recv_plan.recv_record_counts + node);
            }
            // work items: process_tokens * num_topk
            const int total_work = process_tokens * num_topk;
            int expert_offset = (num_local_node_experts) * (node - local_node);
            int rank_offset = NUM_MAX_NVL_PEERS * (node - local_node);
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
                            const int original_token_idx =
                                ld_nc_global(rdma_x_src_idx);
                            EP_DEVICE_ASSERT(
                                original_token_idx >= 0 &&
                                original_token_idx < num_max_dispatch_tokens_per_rank);
                            atomicOr(this_node_forward_rank_mask + original_token_idx, bit);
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
        int process_tokens = (responsible_expert_static_node == local_node)
            ? num_tokens : __ldg(node_tokens + responsible_expert_static_node);
        {
            const auto recv_plan =
                layered_adaptive_detail::dispatch_compact_plan_view(
                        workspace, num_experts, num_sms,
                        num_max_dispatch_tokens_per_rank);
            // Inbound layout is self-described by that peer's wire header and
            // is independent of whether this rank selected Compact outbound.
            if (responsible_expert_static_node != local_node &&
                    __ldg(recv_plan.recv_layout_modes +
                          responsible_expert_static_node) ==
                        static_cast<int>(
                            layered_adaptive_detail::LayeredPeerLayoutMode::kCompact))
                process_tokens = __ldg(recv_plan.recv_record_counts +
                                       responsible_expert_static_node);
        }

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
        int rank_offset =
            NUM_MAX_NVL_PEERS * (responsible_notify_node - local_node);
        const auto dst_rank = (responsible_expert_idx - expert_offset) / num_local_experts;
        const auto dst_expert_local_idx = (responsible_expert_idx - expert_offset) % num_local_experts;
        const auto num_tokens_sent = shared_num_tokens_sent_per_expert[responsible_expert_idx - sm_id * num_warp_groups]; // no need to sub expert_offset

        // Wait local sends issued and send expert counts
        while (ld_volatile_global(atomic_finish_counter_per_expert + responsible_expert_idx) != FINISHED_SUM_TAG * 2) {
            __builtin_amdgcn_s_sleep(NUM_WAIT_CYCLES_TIMES_64);
            // __threadfence();
        }

        auto dst_ptr = reinterpret_cast<uint64_t>(rdma_recv_count + dst_expert_local_idx * num_ranks + rank + rank_offset);
        auto dst_p2p_ptr = dst_rank == rank ? dst_ptr : get_nvl_buffer_p2p_ptr(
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
        LowLatencyExpertMask* recv_weights_expert_mask = reinterpret_cast<LowLatencyExpertMask*>(packed_recv_src_info + num_local_experts * num_ranks * num_max_dispatch_tokens_per_rank);
        const auto recv_range = packed_recv_layout_range + local_expert_idx * num_ranks;

        // Shared between sub-warps in warp groups
        __shared__ int shared_num_recv_tokens[kNumMaxWarpGroups], shared_recv_token_begin_idx[kNumMaxWarpGroups];

        // Wait tokens to arrive
        // NOTES: using sub-warp 1 to overlap with sub-warp 0
        int num_recv_tokens = 0, recv_token_begin_idx = 0;
        EP_DEVICE_ASSERT(num_warps_per_group > 1 and num_warp_groups < 15);
        if (sub_warp_id == 1 and lane_id == 0) {
            while ((num_recv_tokens = ld_volatile_global(reinterpret_cast<int*>(rdma_recv_count + local_expert_idx * num_ranks + src_rank))) == 0){
                __builtin_amdgcn_s_sleep(NUM_WAIT_CYCLES_TIMES_64);
                // __threadfence();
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
        EP_DEVICE_ASSERT(num_scales <= kWarpSize);
        for (int i = sub_warp_id; i < num_recv_tokens; i += num_warps_per_group) {
            // Copy source info
            const auto src_src_idx = reinterpret_cast<int*>(rdma_recv_x_uint8 + i * num_bytes_per_msg);

            if (lane_id == 0) {
                const int recv_src_info_idx = ld_nc_global(src_src_idx);
                const int flat_key = src_rank * num_max_dispatch_tokens_per_rank + recv_src_info_idx;
                const int local_weight = ld_nc_global(reinterpret_cast<int*>(src_src_idx + 1));
                recv_src_info[flat_key] = pack2<int, int64_t>(recv_token_begin_idx + i, local_weight);
                const LowLatencyExpertMask bit = LowLatencyExpertMask{1} << local_expert_idx;
                atomicOr(recv_weights_expert_mask + flat_key, bit);
                const int node_meta_stride =
                    NUM_MAX_NVL_PEERS * num_max_dispatch_tokens_per_rank;

                const int old = atomicCAS(recv_token_unique_map + flat_key, -1, -2);
                if (old == -1) {
                    const int unique_idx = atomicAdd(recv_token_unique_counter, 1); // Unified storage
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
    // Both Plan variants share this workspace.  Leaving standalone Plan ready
    // would let a following fused classifier consume the previous generation
    // before its classifier wave publishes the new one.
    if (sm_id == 0 && thread_id == 0) {
        const auto final_plan =
            layered_adaptive_detail::dispatch_compact_plan_view(
                    workspace, num_experts, num_sms,
                    num_max_dispatch_tokens_per_rank);
        st_na_release(final_plan.plan_ready, 0);
    }
}

void dispatch_ll_layered_adaptive_impl(void* packed_recv_x, void* packed_recv_x_scales,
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
              void* workspace, int num_device_sms, hipStream_t stream,
              int low_latency_route_mode) {

    constexpr int kLayeredOptMinSms = 48;
    constexpr int kLayeredOptMaxSms = 80;
    constexpr int kNumMaxTopK = 16;
    EP_HOST_ASSERT(num_topk > 0 && num_topk <= kNumMaxTopK);
    EP_HOST_ASSERT(quant_type >= 0 && quant_type <= 3);
    EP_HOST_ASSERT(quant_group_size == 0 || quant_group_size == QUANTIZATION_GROUPSIZE);
    EP_HOST_ASSERT(quant_type != 3 || (fp8_round_scale && quant_group_size == QUANTIZATION_GROUPSIZE));
    const auto ll_cfg = get_layered_opt_launch_config(num_experts, num_ranks, num_device_sms,
                                                      kLayeredOptMinSms, kLayeredOptMaxSms, num_topk);
    const auto num_warp_groups = ll_cfg.num_warp_groups;
    const auto num_warps_per_group = ll_cfg.num_warps_per_group;
    const auto num_warps = ll_cfg.num_warps;
    const auto grouped_sms = ll_cfg.num_sms;
    const auto num_sms = num_device_sms;

    // Workspace checks
    auto atomic_counter_per_expert = reinterpret_cast<int*>(workspace);
    auto atomic_finish_counter_per_expert = atomic_counter_per_expert + num_experts;
    EP_HOST_ASSERT(
        (num_experts * 2 + num_sms) * sizeof(int) <= NUM_WORKSPACE_BYTES);
    EP_HOST_ASSERT(low_latency_route_mode == 5 &&
                   "layered_adaptive dispatch requires DEVELOP_ADAPTIVE");
    EP_HOST_ASSERT(num_tokens <= num_max_dispatch_tokens_per_rank);
    const size_t max_num_bytes_per_msg_per_rank =
        num_max_dispatch_tokens_per_rank *
        (sizeof(int4) + std::max(hidden * sizeof(hip_bfloat16),
         hidden + (hidden / QUANTIZATION_GROUPSIZE) * sizeof(float)) +
         num_topk * sizeof(int64_t) + num_topk * sizeof(float));
    EP_HOST_ASSERT(
        (static_cast<size_t>(num_ranks / NUM_MAX_NVL_PEERS) + 1) *
        max_num_bytes_per_msg_per_rank <= send_buffer_bytes);
    const size_t compact_plan_words =
        layered_adaptive_detail::dispatch_compact_plan_words(
            num_experts, num_sms, num_max_dispatch_tokens_per_rank);
    EP_HOST_ASSERT(compact_plan_words * sizeof(uint32_t) <= NUM_WORKSPACE_BYTES);
    // The classifier assigns one token to each lane. Its capacity is
    // independent of hidden size and payload quantization.
    const bool use_overlap_classifier =
        num_tokens > 0 && num_tokens <= kWarpSize;
    uint64_t classifier_compact_record_mask = 0;
    const layered_adaptive_detail::LayeredTransferShape transfer_shape = {
        static_cast<uint32_t>(hidden),
        static_cast<uint32_t>(num_topk),
        static_cast<uint32_t>(quant_type),
        static_cast<uint32_t>(quant_group_size),
    };
    const uint32_t record_bytes = static_cast<uint32_t>(
        layered_adaptive_detail::layered_dispatch_record_bytes(
            transfer_shape));
    const auto& cost_model =
        layered_adaptive_detail::cached_layered_peer_cost_model();
    const uint32_t num_nodes = static_cast<uint32_t>(
        num_ranks / NUM_MAX_NVL_PEERS);
    const uint32_t remote_peer_count = num_nodes > 1 ? num_nodes - 1 : 0;
    uint32_t compact_record_limit =
        layered_adaptive_detail::layered_dispatch_compact_record_limit(
            cost_model, static_cast<uint32_t>(num_tokens), record_bytes,
            remote_peer_count, !use_overlap_classifier);
    const bool test_force_adaptive =
        layered_adaptive_detail::test_force_dispatch_adaptive_enabled();
    if (test_force_adaptive &&
            layered_adaptive_detail::test_force_dispatch_compact_enabled() &&
            num_tokens > 1) {
        compact_record_limit = static_cast<uint32_t>(num_tokens - 1);
    }
    if (use_overlap_classifier) {
        classifier_compact_record_mask =
            compact_record_limit == 0 ? uint64_t{0} :
            compact_record_limit >= kWarpSize - 1 ? ~uint64_t{1} :
            (uint64_t{1} << (compact_record_limit + 1)) - 2;
    }
    // Dispatch owns only its own admission. Combine builds its own Plan.
    // If Dispatch cannot select Compact for any non-empty peer count, keep
    // the canonical Dense kernel completely outside the Adaptive call graph.
    // This is the only branch that removes Compact register allocation and
    // device-call ABI overhead rather than merely skipping it at runtime.
    const bool use_canonical_dense_hot_path =
        compact_record_limit == 0 && !test_force_adaptive;
    if (use_canonical_dense_hot_path) {
        if (layered_adaptive_detail::test_peer_layout_telemetry_enabled()) {
            std::fprintf(
                stderr,
                "DEEPEP_LL_STAGE_ROUTE stage=dispatch rank=%d "
                "backend=layered_opt limit=0\n", rank);
            std::fflush(stderr);
        }
        dispatch_ll_layered_opt(
            packed_recv_x, packed_recv_x_scales, packed_recv_src_info,
            packed_recv_weight_info, packed_recv_layout_range,
            packed_recv_count, global_atomic_counter, recv_token_unique_map,
            recv_token_unique_counter, recv_token_meta, rdma_recv_x,
            rdma_recv_count, rdma_node_recv_flag, rdma_x, x, topk_idx,
            topk_weights, node_topk_froward_rank_mask, node_tokens,
            next_clean, num_next_clean_int, next_clean_node_tokens,
            num_next_clean_node_tokens, num_tokens, hidden,
            num_max_dispatch_tokens_per_rank, num_topk, num_experts, rank,
            num_ranks, curr_xdp_reg, nvl_buffer_ptrs,
            low_latency_buffer_idx, signaling_buffer_bytes_aligned,
            send_buffer_bytes, send_buffer_stride, recv_buffer_stride,
            quant_type, quant_group_size, fp8_round_scale, workspace,
            num_device_sms, stream,
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE);
        return;
    }
    if (!use_overlap_classifier) {
        SETUP_LAUNCH_CONFIG(
            1, layered_adaptive_detail::kDispatchPlanThreads, stream);
        LAUNCH_KERNEL_NON_COOPERATIVE(
            &cfg,
            layered_adaptive_detail::dispatch_ll_layered_adaptive_plan,
            workspace, topk_idx, num_tokens, num_topk, num_experts,
            num_sms, num_max_dispatch_tokens_per_rank,
            num_ranks / NUM_MAX_NVL_PEERS,
            rank / NUM_MAX_NVL_PEERS, compact_record_limit);
    }
    constexpr int magic = 0;

#define SELECT_DISPATCH_ADAPTIVE_VARIANT(hidden, quant, qgroup) \
    (use_overlap_classifier \
        ? dispatch_ll_layered_adaptive<hidden, quant, qgroup, true> \
        : dispatch_ll_layered_adaptive<hidden, quant, qgroup, false>)

#define DISPATCH_LAUNCH_CASE_ADAPTIVE(hidden) { \
    auto dispatch_func = SELECT_DISPATCH_ADAPTIVE_VARIANT(hidden, 0, 0); \
    if (quant_group_size == 0) { \
        switch (quant_type) { \
            case 1: dispatch_func = SELECT_DISPATCH_ADAPTIVE_VARIANT(hidden, 1, 0); break; \
            case 2: dispatch_func = SELECT_DISPATCH_ADAPTIVE_VARIANT(hidden, 2, 0); break; \
        } \
    } else { \
        switch (quant_type) { \
            case 1: dispatch_func = SELECT_DISPATCH_ADAPTIVE_VARIANT(hidden, 1, QUANTIZATION_GROUPSIZE); break; \
            case 2: dispatch_func = SELECT_DISPATCH_ADAPTIVE_VARIANT(hidden, 2, QUANTIZATION_GROUPSIZE); break; \
            case 3: dispatch_func = SELECT_DISPATCH_ADAPTIVE_VARIANT(hidden, 3, QUANTIZATION_GROUPSIZE); break; \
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
              num_warp_groups, num_warps_per_group, grouped_sms, workspace, classifier_compact_record_mask, fp8_round_scale); } break

    SETUP_LAUNCH_CONFIG(num_sms, num_warps * kWarpSize, stream);
    SWITCH_HIDDEN(DISPATCH_LAUNCH_CASE_ADAPTIVE);
    if (layered_adaptive_detail::test_peer_layout_telemetry_enabled()) {
        std::fprintf(
            stderr,
            "DEEPEP_LL_STAGE_ROUTE stage=dispatch rank=%d "
            "backend=adaptive limit=%u forced=%d\n",
            rank, compact_record_limit, test_force_adaptive ? 1 : 0);
        report_dispatch_adaptive_plan(
            workspace, num_experts, num_sms,
            num_max_dispatch_tokens_per_rank, rank,
            num_ranks / NUM_MAX_NVL_PEERS, stream);
    }
#undef DISPATCH_LAUNCH_CASE_ADAPTIVE
#undef SELECT_DISPATCH_ADAPTIVE_VARIANT
}

} // namespace internode_ll
} // namespace deep_ep
