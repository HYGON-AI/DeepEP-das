// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "api.cuh"
#include "exception.cuh"
#include "internode_ll_adaptive_impls/layered_data_plane_calibration.cu"
#include "internode_ll_adaptive_impls/internode_ll_adaptive_dispatch.cu"
#include "internode_ll_adaptive_impls/internode_ll_adaptive_combine.cu"

namespace deep_ep {
namespace internode_ll {

namespace {

constexpr int kDevelopAdaptiveRoute = 5;

void assert_adaptive_route(int route_mode) {
    EP_HOST_ASSERT(route_mode == kDevelopAdaptiveRoute);
}

} // namespace

void dispatch_ll_layered_develop_facade(
        void* packed_recv_x, void* packed_recv_x_scales,
        int64_t* packed_recv_src_info, float* packed_recv_weight_info,
        int64_t* packed_recv_layout_range, int* packed_recv_count,
        int* global_atomic_counter, int* recv_token_unique_map,
        int* recv_token_unique_counter, int64_t* recv_token_meta,
        void* rdma_recv_x, int64_t* rdma_recv_count,
        int64_t* rdma_node_recv_flag, void* rdma_x, const void* x,
        const int64_t* topk_idx, const float* topk_weights,
        uint32_t* node_topk_froward_rank_mask, int* node_tokens,
        int64_t* next_clean, int num_next_clean_int,
        int64_t* next_clean_node_tokens, int num_next_clean_node_tokens,
        int num_tokens, int hidden, int num_max_dispatch_tokens_per_rank,
        int num_topk, int num_experts, int rank, int num_ranks,
        volatile uint32_t* curr_xdp_reg, void** nvl_buffer_ptrs,
        int low_latency_buffer_idx, size_t signaling_buffer_bytes_aligned,
        size_t send_buffer_bytes, size_t send_buffer_stride,
        size_t recv_buffer_stride, int quant_type, int quant_group_size,
        bool fp8_round_scale, void* workspace, int num_device_sms,
        hipStream_t stream, int low_latency_route_mode) {
    assert_adaptive_route(low_latency_route_mode);
    dispatch_ll_layered_adaptive_impl(
            packed_recv_x, packed_recv_x_scales, packed_recv_src_info,
            packed_recv_weight_info, packed_recv_layout_range, packed_recv_count,
            global_atomic_counter, recv_token_unique_map,
            recv_token_unique_counter, recv_token_meta, rdma_recv_x,
            rdma_recv_count, rdma_node_recv_flag, rdma_x, x, topk_idx,
            topk_weights, node_topk_froward_rank_mask, node_tokens, next_clean,
            num_next_clean_int, next_clean_node_tokens,
            num_next_clean_node_tokens, num_tokens, hidden,
            num_max_dispatch_tokens_per_rank, num_topk, num_experts, rank,
            num_ranks, curr_xdp_reg, nvl_buffer_ptrs, low_latency_buffer_idx,
            signaling_buffer_bytes_aligned, send_buffer_bytes,
            send_buffer_stride, recv_buffer_stride, quant_type,
            quant_group_size, fp8_round_scale, workspace, num_device_sms,
        stream, low_latency_route_mode);
}

void combine_ll_layered_develop_facade(
        void* combined_x, void* rdma_recv_x, int64_t* rdma_recv_flag,
        int64_t* rdma_node_recv_flag, void* rdma_send_x, const void* x,
        const int64_t* topk_idx, const float* topk_weights,
        const uint32_t* node_topk_froward_rank_mask, int* node_tokens,
        const int64_t* src_info, const float* weight_info,
        int* recv_token_unique_counter, int64_t* recv_token_meta,
        const int64_t* layout_range, int* global_atomic_counter,
        int* atomic_counter_per_node, int64_t* next_clean,
        int num_next_clean_int, int64_t* next_clean_node_tokens,
        int num_next_clean_node_tokens, int num_combined_tokens, int hidden,
        int num_max_dispatch_tokens_per_rank, int num_topk, int num_experts,
        int rank, int num_ranks, volatile uint32_t* curr_xdp_reg,
        void** nvl_buffer_ptrs, int low_latency_buffer_idx,
        size_t signaling_buffer_bytes_aligned, size_t send_buffer_bytes,
        size_t send_buffer_stride, size_t recv_buffer_stride, void* workspace,
        int num_device_sms, int num_sms, hipStream_t stream,
        int low_latency_route_mode) {
    assert_adaptive_route(low_latency_route_mode);
    combine_ll_layered_adaptive_impl(
            combined_x, rdma_recv_x, rdma_recv_flag, rdma_node_recv_flag,
            rdma_send_x, x, topk_idx, topk_weights,
            node_topk_froward_rank_mask, node_tokens, src_info, weight_info,
            recv_token_unique_counter, recv_token_meta, layout_range,
            global_atomic_counter, atomic_counter_per_node, next_clean,
            num_next_clean_int, next_clean_node_tokens,
            num_next_clean_node_tokens, num_combined_tokens, hidden,
            num_max_dispatch_tokens_per_rank, num_topk, num_experts, rank,
            num_ranks, curr_xdp_reg, nvl_buffer_ptrs, low_latency_buffer_idx,
            signaling_buffer_bytes_aligned, send_buffer_bytes,
            send_buffer_stride, recv_buffer_stride, workspace, num_device_sms,
        num_sms, stream, low_latency_route_mode);
}

} // namespace internode_ll
} // namespace deep_ep
