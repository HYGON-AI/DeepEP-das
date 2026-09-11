// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "internode_ll_adaptive_plan.cuh"

namespace deep_ep {
namespace internode_ll {
namespace layered_adaptive_detail {

// The fused Plan assigns each active peer to one wave. Lanes construct
// deterministic prefix slots; the two mask arrays are Plan-local staging.
__device__ __forceinline__ void combine_ll_layered_adaptive_plan_body(
        void* workspace, const uint32_t* node_topk_froward_rank_mask,
        const int64_t* topk_idx, const int* node_tokens,
        int num_topk, int num_experts,
        int num_combined_tokens, int num_max_dispatch_tokens_per_rank,
        int nodes_nums, int local_node,
        uint32_t record_bytes, LayeredPeerCostModel cost_model) {
    const int thread_id = static_cast<int>(threadIdx.x);
    const int lane_id = thread_id % kWarpSize;
    const int warp_id = thread_id / kWarpSize;
    __shared__ float shared_cost_model_values[7];
    __shared__ uint32_t shared_cost_model_valid;
    if (thread_id == 0) {
        shared_cost_model_values[0] = cost_model.plan_launch_us;
        shared_cost_model_values[1] = cost_model.pack_gbps;
        shared_cost_model_values[2] = cost_model.scatter_gbps;
        shared_cost_model_values[3] = cost_model.rdma_fixed_us;
        shared_cost_model_values[4] = cost_model.rdma_gbps;
        shared_cost_model_values[5] = cost_model.notify_us;
        shared_cost_model_values[6] = cost_model.uncertainty_us;
        shared_cost_model_valid = cost_model.valid;
    }
    const auto plan = combine_compact_plan_view(
        workspace, num_max_dispatch_tokens_per_rank);

    if (thread_id < NUM_MAX_NODES) {
        plan.peer_record_counts[thread_id] = 0;
        plan.peer_compact_modes[thread_id] = 0;
        plan.incoming_compact_modes[thread_id] = 0;
    }

    const int experts_per_node = num_experts / nodes_nums;
    for (int token = thread_id; token < num_combined_tokens;
         token += blockDim.x) {
        uint32_t egress_node_mask = 0;
        uint32_t incoming_node_mask = 0;
        for (int node = 0; node < nodes_nums; ++node) {
            const uint32_t rank_mask = __ldg(
                node_topk_froward_rank_mask +
                node * num_max_dispatch_tokens_per_rank + token);
            if (node != local_node && rank_mask != 0)
                egress_node_mask |= 1U << node;
        }
        {
            for (int topk_slot = 0; topk_slot < num_topk; ++topk_slot) {
                const int expert = static_cast<int>(__ldg(
                    topk_idx + token * num_topk + topk_slot));
                if (expert >= 0) {
                    const int node = expert / experts_per_node;
                    if (node != local_node)
                        incoming_node_mask |= 1U << node;
                }
            }
        }
        plan.token_node_masks[token] = egress_node_mask;
        plan.incoming_node_masks[token] = incoming_node_mask;
    }
    __syncthreads();

    if (warp_id < NUM_MAX_NODES && warp_id < nodes_nums) {
        const int node = warp_id;
        int peer_count = 0;
        int incoming_count = 0;
        for (int base = 0; base < num_combined_tokens; base += kWarpSize) {
            const int token = base + lane_id;
            const bool egress_selected = token < num_combined_tokens &&
                node != local_node &&
                (__ldg(plan.token_node_masks + token) & (1U << node));
            const bool incoming_selected = token < num_combined_tokens &&
                node != local_node &&
                (__ldg(plan.incoming_node_masks + token) & (1U << node));
            const uint64_t egress_lanes = __ballot(egress_selected);
            peer_count += __popcll(egress_lanes);
            {
                incoming_count += __popcll(__ballot(incoming_selected));
            }
        }
        int peer_compact = 0;
        int incoming_compact = 0;
        if (lane_id == 0) {
            const LayeredPeerCostModel owner_cost_model{
                shared_cost_model_values[0], shared_cost_model_values[1],
                shared_cost_model_values[2], shared_cost_model_values[3],
                shared_cost_model_values[4], shared_cost_model_values[5],
                shared_cost_model_values[6], shared_cost_model_valid};

            plan.peer_record_counts[node] = peer_count;
            const int dense_peer_records = node == local_node
                ? 0 : __ldg(node_tokens + node);
            peer_compact = dense_peer_records > 0 &&
                layered_peer_compact_is_cheaper(
                    owner_cost_model,
                    static_cast<uint32_t>(dense_peer_records),
                    static_cast<uint32_t>(peer_count), record_bytes, 0.0f);
            incoming_compact = node != local_node &&
                num_combined_tokens > 0 && layered_peer_compact_is_cheaper(
                    owner_cost_model,
                    static_cast<uint32_t>(num_combined_tokens),
                    static_cast<uint32_t>(incoming_count), record_bytes,
                    0.0f);
            plan.peer_compact_modes[node] = peer_compact;
            plan.incoming_compact_modes[node] = incoming_compact;
        }
        peer_compact = __shfl(peer_compact, 0);
        incoming_compact = __shfl(incoming_compact, 0);

        if (peer_compact != 0 || incoming_compact != 0) {
            int peer_prefix = 0;
            int incoming_prefix = 0;
            for (int base = 0; base < num_combined_tokens;
                 base += kWarpSize) {
                const int token = base + lane_id;
                const bool egress_selected = token < num_combined_tokens &&
                    node != local_node &&
                    (__ldg(plan.token_node_masks + token) & (1U << node));
                const bool incoming_selected =
                    token < num_combined_tokens && node != local_node &&
                    (__ldg(plan.incoming_node_masks + token) & (1U << node));
                const uint64_t egress_lanes = __ballot(egress_selected);
                uint64_t incoming_lanes = 0;
                {
incoming_lanes = __ballot(incoming_selected);
}

                if (peer_compact != 0 && egress_selected) {
                    const int peer_slot = peer_prefix + __popcll(
                        egress_lanes & ((uint64_t{1} << lane_id) - 1));
                    plan.token_node_slots[
                        node * num_max_dispatch_tokens_per_rank + token] =
                        peer_slot;
                }
                if (incoming_compact != 0 && incoming_selected) {
                    int incoming_slot = -1;
                    {
                        incoming_slot = incoming_prefix + __popcll(
                            incoming_lanes &
                            ((uint64_t{1} << lane_id) - 1));
                    }
                    plan.incoming_node_slots[
                        node * num_max_dispatch_tokens_per_rank + token] =
                        incoming_slot;
                }
                peer_prefix += __popcll(egress_lanes);
                {
incoming_prefix += __popcll(incoming_lanes);
}
            }
        }
    }
    __syncthreads();
    __threadfence();
}

} // namespace layered_adaptive_detail
} // namespace internode_ll
} // namespace deep_ep

namespace deep_ep {
namespace internode_ll {

using layered_adaptive_detail::get_nvl_buffer_p2p_ptr;
using layered_adaptive_detail::grid_barrier;
using layered_adaptive_detail::internode_ll_putmem_nbi;
using layered_adaptive_detail::internode_ll_long_atomic_add_thread;

void report_combine_adaptive_plan(
        void* workspace, int num_max_dispatch_tokens_per_rank,
        int rank, int num_nodes, hipStream_t stream) {
    const auto plan = layered_adaptive_detail::combine_compact_plan_view(
        workspace, num_max_dispatch_tokens_per_rank);
    std::vector<int> counts(num_nodes);
    std::vector<uint32_t> modes(num_nodes), incoming_modes(num_nodes);
    CUDA_CHECK(hipMemcpyAsync(
        counts.data(), plan.peer_record_counts, num_nodes * sizeof(int),
        hipMemcpyDeviceToHost, stream));
    CUDA_CHECK(hipMemcpyAsync(
        modes.data(), plan.peer_compact_modes,
        num_nodes * sizeof(uint32_t), hipMemcpyDeviceToHost, stream));
    CUDA_CHECK(hipMemcpyAsync(
        incoming_modes.data(), plan.incoming_compact_modes,
        num_nodes * sizeof(uint32_t), hipMemcpyDeviceToHost, stream));
    CUDA_CHECK(hipStreamSynchronize(stream));
    std::string line = "DEEPEP_LL_PEER_LAYOUT stage=combine rank=" +
        std::to_string(rank) + " counts=";
    for (int node = 0; node < num_nodes; ++node)
        line += (node == 0 ? "" : ",") + std::to_string(counts[node]);
    line += " modes=";
    for (int node = 0; node < num_nodes; ++node)
        line += (node == 0 ? "" : ",") + std::to_string(modes[node]);
    line += " incoming_modes=";
    for (int node = 0; node < num_nodes; ++node)
        line += (node == 0 ? "" : ",") +
            std::to_string(incoming_modes[node]);
    std::fprintf(stderr, "%s\n", line.c_str());
    std::fflush(stderr);
}

template <int kHidden, int kNumMaxTopk, int kNumNodes = 0>
__global__ __launch_bounds__(1024, 1) void
combine_ll_layered_adaptive(void* combined_x,
        void* rdma_recv_x, int64_t* rdma_recv_flag, int64_t* rdma_node_recv_flag, void* rdma_send_x,
        const void* x, const int64_t* topk_idx, const float* topk_weights, const uint32_t* node_topk_froward_rank_mask, int* node_tokens,
        const int64_t* src_info, const float* weight_info, const int64_t* layout_range,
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
        uint32_t plan_record_bytes,
        layered_adaptive_detail::LayeredPeerCostModel plan_cost_model) {

    const auto sm_id = static_cast<int>(blockIdx.x);
    const auto num_sms = static_cast<int>(gridDim.x);
    const auto thread_id = static_cast<int>(threadIdx.x);
    const auto num_threads = static_cast<int>(blockDim.x);
    const auto warp_id = thread_id / kWarpSize, lane_id = get_lane_id();
    const auto num_local_experts = num_experts / num_ranks;
    EP_STATIC_ASSERT(
        kNumNodes == 0 || kNumNodes == 2 || kNumNodes == 4,
        "Unsupported compile-time node count");
    const auto nodes_nums =
        kNumNodes == 0 ? num_ranks / NUM_MAX_NVL_PEERS : kNumNodes;
    const auto local_node = rank / NUM_MAX_NVL_PEERS;
    const auto num_local_node_experts = num_experts / nodes_nums;
    __shared__ uint32_t shared_mask_rank;
    __shared__ uint64_t nvl_buffer_ptrs_shared[2 * NUM_MAX_NVL_PEERS];
    if (thread_id < 2 * NUM_MAX_NVL_PEERS)
        nvl_buffer_ptrs_shared[thread_id] = reinterpret_cast<uint64_t>(nvl_buffer_ptrs[thread_id]);
    // __syncthreads();

    // Every admitted Combine constructs its own current-call Plan. Dispatch
    // may have used canonical Opt and must not be a workspace-state producer.
    // The existing first grid barrier publishes this Plan to the other CTAs.
    if (sm_id == 0) {
        layered_adaptive_detail::combine_ll_layered_adaptive_plan_body(
            reinterpret_cast<void*>(atomic_clean_flag),
            node_topk_froward_rank_mask, topk_idx, node_tokens, num_topk,
            num_experts, num_combined_tokens,
            num_max_dispatch_tokens_per_rank, nodes_nums, local_node,
            plan_record_bytes, plan_cost_model);
    }

    // Data type staffs
    constexpr int kNumElemsPerInt4 = sizeof(int4) / sizeof(hip_bfloat16);
    const size_t hidden_bf16_int4 = kHidden / kNumElemsPerInt4;

    // Message package
    // BF16 mode: always use BF16 for hidden data (ignoring the extra flag slot)
    constexpr size_t num_bytes_per_slot = kHidden * sizeof(hip_bfloat16);
    EP_STATIC_ASSERT(num_bytes_per_slot % sizeof(int4) == 0, "Invalid vectorization");

    size_t combine_recv_buffer_bytes_per_rank =
        nodes_nums * num_max_dispatch_tokens_per_rank * num_bytes_per_slot;
    const auto ori_combine_send_bytes = num_ranks * num_max_dispatch_tokens_per_rank * num_bytes_per_slot;
    const auto rdma_send_x_vec = reinterpret_cast<uint8_t*>(rdma_send_x); // Only save data from the local node.
    const auto rdma_recv_x_vec = reinterpret_cast<uint8_t*>(rdma_recv_x);

    const int remote_node_count = max(nodes_nums - 1, 0);
    const int local_low_rank = local_node * NUM_MAX_NVL_PEERS;
    const int local_high_rank = (local_node + 1) * NUM_MAX_NVL_PEERS;
    // First, store the local tokens in their corresponding weighted locations.
    {
        const int all_loop_token_nums = __ldg(recv_token_unique_counter); // Thread 0 reads data and saves it using LDS.
        for (int token_local_idx = sm_id; token_local_idx < all_loop_token_nums; token_local_idx += num_sms)
        {
            // TODO: Thread 0 reads data and saves it using LDS.
            const int64_t meta        = recv_token_meta[token_local_idx];
            const int  dst_rank    = static_cast<int>(meta & 0xffffffff);
            const int  token_src_idx = static_cast<int>(meta >> 32);
            const int  flat_idx           = dst_rank * num_max_dispatch_tokens_per_rank + token_src_idx;
            const LowLatencyExpertMask* weights_expert_mask = reinterpret_cast<const LowLatencyExpertMask*>(src_info + num_local_experts * num_ranks * num_max_dispatch_tokens_per_rank);
            const LowLatencyExpertMask expert_mask = __ldg(weights_expert_mask + flat_idx);
            // expert_mask cannot be 0 because the tokens being iterated over have already been filtered.
            // if (expert_mask == 0) continue;

            for (int hidden_idx = thread_id; hidden_idx < hidden_bf16_int4; hidden_idx += num_threads) {
                float combined_values[kNumElemsPerInt4] = {0.0f};
                #pragma unroll
                for (int j = 0; j < num_local_experts; ++j) {
                    if (expert_mask & (LowLatencyExpertMask{1} << j)) {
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
    if (sm_id == 0 && warp_id < NUM_MAX_NVL_PEERS && lane_id == 0 &&
        warp_id != (rank % NUM_MAX_NVL_PEERS)) {
        // It is responsible for notifying dst_rank on this node that the local `dst_rank` data (in rdma send) is ready.
        const auto dst_rank = local_node * NUM_MAX_NVL_PEERS + warp_id;
        auto dst_ptr = reinterpret_cast<uint64_t>(rdma_recv_flag + rank);
        auto dst_p2p_ptr = get_nvl_buffer_p2p_ptr(
            nvl_buffer_ptrs_shared, dst_rank, low_latency_buffer_idx,
            send_buffer_stride, recv_buffer_stride, 0,
            reinterpret_cast<uint64_t>(rdma_recv_flag), dst_ptr);
        st_na_release(reinterpret_cast<int*>(dst_p2p_ptr), 1);

        // It waits for `dst_rank` to prepare data to be sent to the local rank.
        while (ld_volatile_global(reinterpret_cast<int*>(rdma_recv_flag + dst_rank)) == 0) {
            __builtin_amdgcn_s_sleep(NUM_WAIT_CYCLES_TIMES_64);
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
            const int blocks_for_slot =
                base_blocks_per_remote + (remote_slot < extra_blocks ? 1 : 0);
            if (inter_block_id < remote_prefix + blocks_for_slot) {
                remote_node =
                    remote_slot >= local_node ? remote_slot + 1 : remote_slot;
                inter_block_rank = inter_block_id - remote_prefix;
                inter_blocks_for_node = blocks_for_slot;
                break;
            }
            remote_prefix += blocks_for_slot;
        }
        bool compact_peer = false;
        {
            const auto compact_plan =
                layered_adaptive_detail::combine_compact_plan_view(
                    reinterpret_cast<void*>(atomic_clean_flag),
                    num_max_dispatch_tokens_per_rank);
            compact_peer =
                __ldg(compact_plan.peer_compact_modes + remote_node) != 0;
        }
        int process_tokens = __ldg(node_tokens + remote_node);
        if (compact_peer)
            process_tokens = num_combined_tokens;
        for (int token_idx = inter_block_rank; token_idx < process_tokens; token_idx += inter_blocks_for_node) { // 0~128 loop
            {
                const int loop_node = remote_node;
                const int responsible_rank =
                    (loop_node - local_node) * NUM_MAX_NVL_PEERS + rank;
                const uint32_t* responsible_node_topk_froward_rank_mask = (node_topk_froward_rank_mask + loop_node * num_max_dispatch_tokens_per_rank);
                if (thread_id == 0) {
                    shared_mask_rank = __ldg(
                        responsible_node_topk_froward_rank_mask + token_idx);
                }
                __syncthreads();
                uint32_t mask_rank = shared_mask_rank;
                if (mask_rank == 0) continue;
                int compact_slot = token_idx;
                {
                    if (compact_peer) {
                        const auto compact_plan =
                            layered_adaptive_detail::combine_compact_plan_view(
                                reinterpret_cast<void*>(atomic_clean_flag),
                                num_max_dispatch_tokens_per_rank);
                        compact_slot = __ldg(compact_plan.token_node_slots +
                                             loop_node *
                                                 num_max_dispatch_tokens_per_rank +
                                             token_idx);
                        EP_DEVICE_ASSERT(compact_slot >= 0 &&
                                         compact_slot <
                                             num_max_dispatch_tokens_per_rank);
                    }
                }
                {
for (int hidden_idx = thread_id; hidden_idx < hidden_bf16_int4; hidden_idx += num_threads) {
                    float combined_values[kNumElemsPerInt4] = {0.0f};
                    const uint64_t rdma_buffer_row_ptr = reinterpret_cast<uint64_t>(
                        reinterpret_cast<uint8_t*>(rdma_send_x_vec) +
                        (responsible_rank * num_max_dispatch_tokens_per_rank + token_idx) *
                        num_bytes_per_slot);
                    if constexpr (kNumNodes == 2) {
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
                    } else {
                    uint32_t remaining_mask = mask_rank;
                    while (remaining_mask != 0) {
                        const int i = __builtin_ctz(remaining_mask);
                        remaining_mask &= remaining_mask - 1;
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
                    }

                    auto combined_bf16 = reinterpret_cast<hip_bfloat16*>(combined_values);
                    #pragma unroll
                    for (int k = 0; k < kNumElemsPerInt4; ++k)
                        combined_bf16[k] = static_cast<hip_bfloat16>(combined_values[k]);
                    const int4 combined_int4 = *reinterpret_cast<int4*>(combined_values);
                    auto rdma_buffer_row = reinterpret_cast<int4*>(
                        reinterpret_cast<uint8_t*>(rdma_send_x_vec) +
                        ori_combine_send_bytes +
                        (compact_peer
                            ? loop_node * num_max_dispatch_tokens_per_rank *
                                  num_bytes_per_slot +
                                  compact_slot * num_bytes_per_slot
                            : (loop_node * num_max_dispatch_tokens_per_rank +
                               token_idx) * num_bytes_per_slot));
                    rdma_buffer_row[hidden_idx] = combined_int4;

                }
}
            }
        }
        __threadfence_system();
        grid_barrier(atomic_counter_per_node + remote_node,
                     inter_blocks_for_node, false, 2, magic, rank
                     );
        // All ranks on this node are responsible for ensuring that data sent
        // to this rank and its peers with the same ID is ready.
        if (inter_block_rank == 0 && warp_id == 0) {
            const auto dst_rank =
                (remote_node - local_node) * NUM_MAX_NVL_PEERS + rank;
            int records_to_send = process_tokens;
            size_t send_record_bytes = num_bytes_per_slot;
            size_t src_offset = ori_combine_send_bytes +
                remote_node * num_max_dispatch_tokens_per_rank *
                    num_bytes_per_slot;
            size_t dst_offset = local_node * num_max_dispatch_tokens_per_rank *
                num_bytes_per_slot;
            {
                if (compact_peer) {
                    const auto compact_plan =
                        layered_adaptive_detail::combine_compact_plan_view(
                            reinterpret_cast<void*>(atomic_clean_flag),
                            num_max_dispatch_tokens_per_rank);
                    records_to_send = __ldg(
                        compact_plan.peer_record_counts + remote_node);
                    send_record_bytes = num_bytes_per_slot;
                    src_offset = ori_combine_send_bytes +
                        remote_node * num_max_dispatch_tokens_per_rank *
                            num_bytes_per_slot;
                    dst_offset = local_node * num_max_dispatch_tokens_per_rank *
                        num_bytes_per_slot;
                }
            }
            const auto src_ptr = reinterpret_cast<int*>(
                reinterpret_cast<uint8_t*>(rdma_send_x_vec) + src_offset);
            const auto dst_ptr = reinterpret_cast<int*>(
                reinterpret_cast<uint8_t*>(rdma_recv_x_vec) + dst_offset);

            internode_ll_putmem_nbi(
            reinterpret_cast<signed char*>(dst_ptr), reinterpret_cast<signed char*>(src_ptr), num_ranks, dst_rank, remote_node, records_to_send * send_record_bytes); // use remote_node qp

            // Notify the peer node of the same rank
            int64_t* dst_flag_ptr =(rdma_node_recv_flag + local_node);
            if (lane_id == 0) {
                const uint64_t wire_header =
                    layered_adaptive_detail::encode_layered_peer_wire_header(
                        compact_peer
                            ? layered_adaptive_detail::LayeredPeerLayoutMode::kCompact
                            : layered_adaptive_detail::LayeredPeerLayoutMode::kDense,
                        static_cast<uint32_t>(records_to_send),
                        static_cast<uint32_t>(
                            records_to_send * send_record_bytes),
                        static_cast<uint32_t>(low_latency_buffer_idx));
                internode_ll_long_atomic_add_thread(
                    dst_flag_ptr, static_cast<long>(wire_header),
                    num_ranks, dst_rank, remote_node); // use remote_node qp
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
                    shared_mask_rank = __ldg(
                        responsible_node_topk_froward_rank_mask + token_idx);
                }
                __syncthreads();
                uint32_t mask_rank = shared_mask_rank;
                if (mask_rank == 0) continue;
                const uint64_t rdma_buffer_row_ptr = reinterpret_cast<uint64_t>(
                    reinterpret_cast<uint8_t*>(rdma_send_x_vec) +
                    (responsible_rank * num_max_dispatch_tokens_per_rank + token_idx) *
                    num_bytes_per_slot);
                for (int hidden_idx = thread_id; hidden_idx < hidden_bf16_int4; hidden_idx += num_threads) {
                    float combined_values[kNumElemsPerInt4] = {0.0f};
                    if constexpr (kNumNodes == 2) {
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
                    } else {
                    uint32_t remaining_mask = mask_rank;
                    while (remaining_mask != 0) {
                        const int i = __builtin_ctz(remaining_mask);
                        remaining_mask &= remaining_mask - 1;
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
                    }

                    auto combined_bf16 = reinterpret_cast<hip_bfloat16*>(combined_values);
                    #pragma unroll
                    for (int k = 0; k < kNumElemsPerInt4; ++k)
                        combined_bf16[k] = static_cast<hip_bfloat16>(combined_values[k]);
                    const int4 combined_int4 = *reinterpret_cast<int4*>(combined_values);
                    auto rdma_buffer_row = reinterpret_cast<int4*>(
                        reinterpret_cast<uint8_t*>(rdma_recv_x_vec) +
                        (false
                            ? local_node * num_max_dispatch_tokens_per_rank *
                                  num_bytes_per_slot +
                                  token_idx * num_bytes_per_slot
                            : (local_node * num_max_dispatch_tokens_per_rank +
                               token_idx) * num_bytes_per_slot));
                    rdma_buffer_row[hidden_idx] = combined_int4;

                }
            }
        }
    }
    if (sm_id == 0 && warp_id < nodes_nums && local_node != warp_id) {
        if (lane_id == 0) {
            int64_t wire_header_value = 0;
            while ((wire_header_value = ld_volatile_global(
                        rdma_node_recv_flag + warp_id)) == 0) {
                __builtin_amdgcn_s_sleep(NUM_WAIT_CYCLES_TIMES_64);
            };
            EP_DEVICE_ASSERT(
                layered_adaptive_detail::is_valid_layered_peer_wire_header(
                    static_cast<uint64_t>(wire_header_value),
                    static_cast<uint32_t>(low_latency_buffer_idx)));
            {
                const auto wire_header =
                    layered_adaptive_detail::decode_layered_peer_wire_header(
                        static_cast<uint64_t>(wire_header_value));
                const auto compact_plan =
                    layered_adaptive_detail::combine_compact_plan_view(
                        reinterpret_cast<void*>(atomic_clean_flag),
                        num_max_dispatch_tokens_per_rank);
                st_na_release(
                    compact_plan.incoming_compact_modes + warp_id,
                    wire_header.layout_mode ==
                        layered_adaptive_detail::LayeredPeerLayoutMode::kCompact);
            }
        }
    }
    __threadfence_system();
    grid_barrier(global_atomic_counter, 3 * num_sms, false, 3, magic, rank);

    // Reduce tokens with FP8 cast
    EP_DEVICE_ASSERT(num_topk <= kWarpSize);
    EP_STATIC_ASSERT(kHidden % (kWarpSize * kNumElemsPerInt4) == 0, "Invalid vectorization");
    // The local rdma_recv_x already contains weighted data sent from all nodes.
    for (int token_idx = sm_id; token_idx < num_combined_tokens; token_idx += num_sms) {

        for (int hidden_idx = thread_id; hidden_idx < hidden_bf16_int4; hidden_idx += num_threads) {
            // Iterate through all received node data and sum it directly.
            float combined_values[kNumElemsPerInt4] = {0.0f};
            uint mask_node = 0;
            const int node_iterations = num_topk;
            #pragma unroll
            for (int i = 0; i < node_iterations; ++i) {
                int dst_node = -1;
                {
                    const int reg_topk_idx =
                        static_cast<int>(__ldg(topk_idx + token_idx * num_topk + i));
                    if (reg_topk_idx < 0)
                        continue;
                    dst_node = reg_topk_idx / num_local_node_experts;
                    if (mask_node & (1U << dst_node))
                        continue;
                    mask_node |= 1U << dst_node;
                }

                int receive_slot = token_idx;
                bool compact_incoming = false;
                {
                    if (dst_node != local_node) {
                        const auto compact_plan =
                            layered_adaptive_detail::combine_compact_plan_view(
                                reinterpret_cast<void*>(atomic_clean_flag),
                                num_max_dispatch_tokens_per_rank);
                        compact_incoming =
                            __ldg(compact_plan.incoming_compact_modes +
                                  dst_node) != 0;
                    }
                }
                {
                    if (compact_incoming && dst_node != local_node) {
                        const auto compact_plan =
                            layered_adaptive_detail::combine_compact_plan_view(
                                reinterpret_cast<void*>(atomic_clean_flag),
                                num_max_dispatch_tokens_per_rank);
                        receive_slot = __ldg(
                            compact_plan.incoming_node_slots +
                            dst_node * num_max_dispatch_tokens_per_rank +
                            token_idx);
                        EP_DEVICE_ASSERT(
                            receive_slot >= 0 &&
                            receive_slot <
                                num_max_dispatch_tokens_per_rank);
                    }
                }
                const auto rdma_buffer_bytes =
                    reinterpret_cast<const uint8_t*>(rdma_recv_x) +
                    (compact_incoming
                        ? dst_node * num_max_dispatch_tokens_per_rank *
                              num_bytes_per_slot +
                              receive_slot * num_bytes_per_slot
                        : (dst_node * num_max_dispatch_tokens_per_rank +
                           token_idx) * num_bytes_per_slot);
                {
                    auto x_vec = ld_nc_global(
                        reinterpret_cast<const int4*>(rdma_buffer_bytes) +
                        hidden_idx);
                    const auto x_bf16 =
                        reinterpret_cast<hip_bfloat16*>(&x_vec);
                    #pragma unroll
                    for (int j = 0; j < kNumElemsPerInt4; ++j)
                        combined_values[j] += static_cast<float>(x_bf16[j]);
                }
            }

            // Write results
            int4& combined_int4 = *reinterpret_cast<int4*>(combined_values);
            auto combined_bf16 = reinterpret_cast<hip_bfloat16*>(&combined_values);
            #pragma unroll
            for (int j = 0; j < kNumElemsPerInt4; ++j)
                combined_bf16[j] = static_cast<hip_bfloat16>(combined_values[j]);
            (reinterpret_cast<int4*>(combined_x) + token_idx * hidden_bf16_int4)[hidden_idx] = combined_int4;
        }
    }
}

void combine_ll_layered_adaptive_impl(void* combined_x,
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
                            int low_latency_route_mode) {

    constexpr int kNumMaxTopk = 16;
    // Check workspace
    auto atomic_clean_flag = reinterpret_cast<int*>(workspace);
    EP_HOST_ASSERT((1 + num_experts) * sizeof(int) <= NUM_WORKSPACE_BYTES);
    // EP_HOST_ASSERT(sizeof(int) <= NUM_WORKSPACE_BYTES);
    EP_HOST_ASSERT(num_topk > 0 && num_topk <= kNumMaxTopk);
    EP_HOST_ASSERT(low_latency_route_mode == 5 &&
                   "layered_adaptive combine requires DEVELOP_ADAPTIVE");
    const int combine_nodes = num_ranks / NUM_MAX_NVL_PEERS;
    EP_HOST_ASSERT(combine_nodes > 0 && combine_nodes <= NUM_MAX_NODES);
    EP_HOST_ASSERT(num_combined_tokens >= 0 &&
                   num_combined_tokens <= num_max_dispatch_tokens_per_rank);
    const size_t plan_bytes = layered_adaptive_detail::combine_compact_plan_bytes(
        num_max_dispatch_tokens_per_rank);
    // The plan sits at the workspace tail and is disjoint from Dispatch's
    // front workspace.
    EP_HOST_ASSERT((1 + static_cast<size_t>(num_experts)) * sizeof(int) +
                   plan_bytes <= NUM_WORKSPACE_BYTES);
    const uint32_t record_stride = static_cast<uint32_t>(
        static_cast<size_t>(hidden) * sizeof(hip_bfloat16));
    const auto& combine_cost_model =
        layered_adaptive_detail::cached_layered_peer_cost_model();
    const uint32_t combine_compact_record_limit =
        layered_adaptive_detail::layered_peer_compact_record_limit(
            combine_cost_model,
            static_cast<uint32_t>(num_combined_tokens), record_stride,
            /*separate_plan_launch=*/false);
    if (combine_compact_record_limit == 0) {
        if (layered_adaptive_detail::test_peer_layout_telemetry_enabled()) {
            std::fprintf(
                stderr,
                "DEEPEP_LL_STAGE_ROUTE stage=combine rank=%d "
                "backend=layered_opt limit=0\n", rank);
            std::fflush(stderr);
        }
        combine_ll_layered_opt(
            combined_x, rdma_recv_x, rdma_recv_flag, rdma_node_recv_flag,
            rdma_send_x, x, topk_idx, topk_weights,
            node_topk_froward_rank_mask, node_tokens, src_info, weight_info,
            recv_token_unique_counter, recv_token_meta, layout_range,
            global_atomic_counter, atomic_counter_per_node, next_clean,
            num_next_clean_int, next_clean_node_tokens,
            num_next_clean_node_tokens, num_combined_tokens, hidden,
            num_max_dispatch_tokens_per_rank, num_topk, num_experts, rank,
            num_ranks, curr_xdp_reg, nvl_buffer_ptrs,
            low_latency_buffer_idx, signaling_buffer_bytes_aligned,
            send_buffer_bytes, send_buffer_stride, recv_buffer_stride,
            workspace, num_device_sms, num_sms, stream,
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE);
        return;
    }
    int num_warp_groups = 4, num_warps_per_group = 4, num_warps = 16;
    // In combine mode, there is no need to split warp groups; all available CUs are used.
    num_sms = num_device_sms;

    constexpr int magic = 0;

    #define COMBINE_LAUNCH_CASE_NODES(hidden, num_nodes) { \
    auto combine_func = combine_ll_layered_adaptive<hidden, kNumMaxTopk, num_nodes>; \
    LAUNCH_KERNEL_NON_COOPERATIVE(&cfg, combine_func, \
        combined_x, \
        rdma_recv_x, rdma_recv_flag, rdma_node_recv_flag, rdma_send_x, \
        x, topk_idx, topk_weights, node_topk_froward_rank_mask, node_tokens, src_info, weight_info, layout_range, \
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
        num_warp_groups, num_warps_per_group, record_stride, \
        combine_cost_model); } break

    #define COMBINE_LAUNCH_CASE_2N_ADAPTIVE(hidden) \
        COMBINE_LAUNCH_CASE_NODES(hidden, 2)
    #define COMBINE_LAUNCH_CASE_4N_ADAPTIVE(hidden) \
        COMBINE_LAUNCH_CASE_NODES(hidden, 4)
    #define COMBINE_LAUNCH_CASE_GENERIC_ADAPTIVE(hidden) \
        COMBINE_LAUNCH_CASE_NODES(hidden, 0)

    SETUP_LAUNCH_CONFIG(num_sms, num_warps * kWarpSize, stream);
    const int num_nodes = num_ranks / NUM_MAX_NVL_PEERS;
    if (num_nodes == 2) {
        SWITCH_HIDDEN(COMBINE_LAUNCH_CASE_2N_ADAPTIVE);
    } else if (num_nodes == 4) {
        SWITCH_HIDDEN(COMBINE_LAUNCH_CASE_4N_ADAPTIVE);
    } else {
        SWITCH_HIDDEN(COMBINE_LAUNCH_CASE_GENERIC_ADAPTIVE);
    }
    if (layered_adaptive_detail::test_peer_layout_telemetry_enabled()) {
        std::fprintf(
            stderr,
            "DEEPEP_LL_STAGE_ROUTE stage=combine rank=%d "
            "backend=adaptive limit=%u\n",
            rank, combine_compact_record_limit);
        report_combine_adaptive_plan(
            workspace, num_max_dispatch_tokens_per_rank,
            rank, num_nodes, stream);
    }
    #undef COMBINE_LAUNCH_CASE_GENERIC_ADAPTIVE
    #undef COMBINE_LAUNCH_CASE_4N_ADAPTIVE
    #undef COMBINE_LAUNCH_CASE_2N_ADAPTIVE
    #undef COMBINE_LAUNCH_CASE_NODES

}

} // namespace internode_ll
} // namespace deep_ep
