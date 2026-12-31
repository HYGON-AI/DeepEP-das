// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <hip/hip_runtime.h>
#include <vector>

#include "configs.cuh"

namespace deep_ep {

// Intranode runtime
namespace intranode {

void barrier(int **barrier_signal_ptrs, int rank, int num_ranks, hipStream_t stream);

// Selects the `barrier_block` protocol on the current device: remote atomics (default) or
// store-only epochs, for platforms that drop P2P AtomicOps between GPU groups.
void set_store_only_barrier(bool enable);

} // namespace intranode

// Internode runtime
namespace internode {

std::vector<uint8_t> get_unique_id();

int init(const std::vector<uint8_t> &root_unique_id_val, int rank, int num_ranks,
         bool low_latency_mode, int low_latency_nvl_peers = NUM_MAX_NVL_PEERS);

std::pair<void*, void*> alloc(size_t size, size_t alignment);

void *ptr(const void *dest, int pe);

void *ptr_hdp(const void *dest, int pe);

void free(void *ptr_xdp, void *ptr_hdp);

void barrier();

bool has_rdma_atomic();

void finalize();

} // namespace internode

// Layout kernels
namespace layout {

// Only one ordinary IPC group is supported by the histogram.
constexpr int kHistogramThreads = 256;
inline bool use_histogram(int ranks, int experts) {
    return ranks <= NUM_MAX_NVL_PEERS && experts <= 4096 && experts % ranks == 0;
}

void get_dispatch_layout(const int64_t *topk_idx, int *num_tokens_per_rank,
                         int *num_tokens_per_rdma_rank, int *num_tokens_per_expert,
                         bool *is_token_in_rank, int num_tokens, int num_topk, int num_ranks,
                         int num_experts, hipStream_t stream, bool allow_histogram, int64_t *scratch = nullptr);

} // namespace layout

// Intranode kernels
namespace intranode {

void notify_dispatch(const int *num_tokens_per_rank, int *moe_recv_counter_mapped, int num_ranks,
                     const int *num_tokens_per_expert, int *moe_recv_expert_counter_mapped,
                     int64_t *moe_num_recv_tokens_per_experts, int num_experts, int num_tokens,
                     const bool *is_token_in_rank, int *channel_prefix_matrix,
                     int *rank_prefix_matrix_copy, int num_memset_int, int expert_alignment,
                     void **buffer_ptrs, int **barrier_signal_ptrs, int rank, hipStream_t stream,
                     int num_sms, int *scatter_counters, int *scatter_limits,
                     int *scatter_stats, int scatter_capacity,
                     int *scatter_m_indices, int scatter_m_indices_len);

void cached_notify_dispatch(const int *rank_prefix_matrix, int num_memset_int, void **buffer_ptrs,
                            int **barrier_signal_ptrs, int rank, int num_ranks, hipStream_t stream);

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
              int scatter_topk);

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
                         int *scatter_limits, int scatter_topk);

void cached_notify_combine(void **buffer_ptrs, int *send_head, int num_channels,
                           int num_recv_tokens, int num_memset_int, int **barrier_signal_ptrs,
                           int rank, int num_ranks, hipStream_t stream);

void cached_notify_combine_super_node(void **buffer_ptrs, int *send_head, int num_channels,
                                      int num_recv_tokens, int num_memset_int,
                                      int **barrier_signal_ptrs, int rank, int num_ranks,
                                      hipStream_t stream);

void combine(hipDataType type, void *recv_x, float *recv_topk_weights, const void *x,
             const float *topk_weights, const void *bias_0, const void *bias_1, const int *src_idx,
             const int *rank_prefix_matrix, const int *channel_prefix_matrix, int *send_head,
             int num_tokens, int num_recv_tokens, int hidden, int num_topk, void **buffer_ptrs,
             int rank, int num_ranks, hipStream_t stream, int num_sms, int num_max_send_tokens,
             int num_recv_buffer_tokens);

void combine_super_node(hipDataType type, void *recv_x, float *recv_topk_weights,
                        const void *x, const float *topk_weights, const void *bias_0,
                        const void *bias_1, const int *src_idx,
                        const int *rank_prefix_matrix, const int *channel_prefix_matrix,
                        int *send_head, int num_tokens, int num_recv_tokens, int hidden,
                        int num_topk, void **buffer_ptrs, int rank, int num_ranks,
                        hipStream_t stream, int num_sms, int num_max_send_tokens,
                        int num_recv_buffer_tokens);

// One-sided combine: the gather writes into the peer's buffer; no credit ring.
// `x_rows` bounds the expanded buffer that the gather index addresses.
void combine_gather(hipDataType type, void *recv_x, const void *x, int x_rows, const void *bias_0,
                 const void *bias_1, const int *src_idx, const int *rank_prefix_matrix,
                 const int *send_head, int num_recv_tokens, int num_slots, int hidden,
                 void **buffer_ptrs, int **barrier_signal_ptrs, int rank, int num_ranks,
                 hipStream_t stream, const int *gather_index, const int64_t *gather_topk_ids,
                 const float *gather_weights, int gather_topk, const float *topk_weights,
                 float *recv_topk_weights, int num_topk);

} // namespace intranode

// Internode kernels
namespace internode {

struct ScatterArgs {
    int4 *x;
    int *index, *m_indices;
    float *weights;
    int *counters;
    // Non-null only for fixed-capacity overflow mode: exclusive valid-row limit per expert.
    int *limits;
    int rows, topk;
};

struct GatherArgs {
    const int *index;
    const int64_t *ids;
    const float *weights;
    int topk, rows;
};

// The sender reserves this many per-token destination slots at most.
constexpr int kMaxTopkRDMARanks = 8;

int get_source_meta_bytes();

void notify_dispatch(const int *num_tokens_per_rank, int *moe_recv_counter_mapped, int num_ranks,
                     const int *num_tokens_per_rdma_rank, int *moe_recv_rdma_counter_mapped,
                     const int *num_tokens_per_expert, int *moe_recv_expert_counter_mapped,
                     int num_experts, const bool *is_token_in_rank, int num_tokens,
                     int num_worst_tokens, int num_channels, int hidden_int4, int num_scales, int num_topk,
                     int expert_alignment, int *rdma_channel_prefix_matrix,
                     int *recv_rdma_rank_prefix_sum, int *gbl_channel_prefix_matrix,
                     int *recv_gbl_rank_prefix_sum, void *rdma_buffer_ptr, void *rdma_buffer_ptr_hdp,
                     int num_max_rdma_chunked_recv_tokens, void **buffer_ptrs,
                     int num_max_nvl_chunked_recv_tokens, int **barrier_signal_ptrs, int rank,
                     hipStream_t stream, int64_t num_rdma_bytes, int64_t num_nvl_bytes,
                     bool low_latency_mode, int *scatter_counters, int *scatter_limits,
                     int *scatter_stats, int scatter_capacity);

void dispatch(void *recv_x, float *recv_x_scales, int64_t *recv_topk_idx, float *recv_topk_weights,
              void *recv_src_meta, const void *x, const float *x_scales, const int64_t *topk_idx,
              const float *topk_weights, int *send_rdma_head, int *send_nvl_head,
              int *recv_rdma_channel_prefix_matrix, int *recv_gbl_channel_prefix_matrix,
              const int *rdma_channel_prefix_matrix, const int *recv_rdma_rank_prefix_sum,
              const int *gbl_channel_prefix_matrix, const int *recv_gbl_rank_prefix_sum,
              const bool *is_token_in_rank, int num_tokens, int hidden_int4, int num_scales,
              int num_topk, int num_experts, int scale_token_stride, int scale_hidden_stride,
              void *rdma_buffer_ptr, void *rdma_buffer_ptr_hdp, int num_max_rdma_chunked_send_tokens,
              int num_max_rdma_chunked_recv_tokens, void **buffer_ptrs,
              int num_max_nvl_chunked_send_tokens, int num_max_nvl_chunked_recv_tokens, int rank,
              int num_ranks, bool is_cached_dispatch, hipStream_t stream, int num_channels,
              bool low_latency_mode, bool rdma_atomic_set, ScatterArgs scatter);

void cached_notify(int hidden_int4, int num_scales, int num_topk_idx, int num_topk_weights,
                   int num_ranks, int num_channels, int num_combined_tokens,
                   int *combined_rdma_head, const int *rdma_channel_prefix_matrix,
                   const int *rdma_rank_prefix_sum, int *combined_nvl_head, void *rdma_buffer_ptr, void *rdma_buffer_ptr_hdp,
                   int num_max_rdma_chunked_recv_tokens, void **buffer_ptrs,
                   int num_max_nvl_chunked_recv_tokens, int **barrier_signal_ptrs, int rank,
                   hipStream_t stream, int64_t num_rdma_bytes, int64_t num_nvl_bytes,
                   bool is_cached_dispatch, bool low_latency_mode);

void combine(hipDataType type, void *combined_x, float *combined_topk_weights,
             const bool *is_combined_token_in_rank, const void *x, const float *topk_weights,
             const void *bias_0, const void *bias_1, const int *combined_rdma_head,
             const int *combined_nvl_head, const void *src_meta,
             const int *rdma_channel_prefix_matrix, const int *rdma_rank_prefix_sum,
             const int *gbl_channel_prefix_matrix, const int *gbl_rank_prefix_sum,
             int num_tokens, int num_combined_tokens, int hidden, int num_topk,
             void *rdma_buffer_ptr, void *rdma_buffer_ptr_hdp, int num_max_rdma_chunked_send_tokens,
             int num_max_rdma_chunked_recv_tokens, void **buffer_ptrs,
             int num_max_nvl_chunked_send_tokens, int num_max_nvl_chunked_recv_tokens, int rank,
             int num_ranks, hipStream_t stream, int num_channels, bool low_latency_mode,
             bool rdma_atomic_set, GatherArgs gather);

} // namespace internode

// Internode low-latency kernels
namespace internode_ll {
struct LayeredDataPlaneCalibrationResult {
    bool valid = false;
    float notify_us = 0.0f;
    float transfer_fixed_us = 0.0f;
    float transfer_gbps = 0.0f;
    float uncertainty_us = 0.0f;
    float small_us = 0.0f;
    float large_us = 0.0f;
};

LayeredDataPlaneCalibrationResult measure_layered_data_plane(
    void* rdma_buffer, void* rdma_buffer_hdp, size_t num_rdma_bytes,
    void* workspace, int rank, int num_ranks, hipStream_t stream);

float measure_layered_plan(
    int rank, int num_ranks, int num_device_sms, hipStream_t stream);

void clean_low_latency_buffer(int64_t* clean_0, int num_clean_int_0,
                                int64_t* clean_1, int num_clean_int_1,
                                hipStream_t stream,
                                int64_t* clean_node_0 = nullptr, int num_clean_node_int_0 = 0,
                                int64_t* clean_node_1 = nullptr, int num_clean_node_int_1 = 0);

void dispatch(void* packed_recv_x, void* packed_recv_x_scales,
                int* packed_recv_src_info, int64_t* packed_recv_layout_range,
                int* packed_recv_count,
                int* global_atomic_counter,
                void* rdma_recv_x, int64_t* rdma_recv_count, void* rdma_x,
                const void* x, const int64_t* topk_idx,
                int64_t* next_clean, int num_next_clean_int,
                int num_tokens, int hidden, int num_max_dispatch_tokens_per_rank,
                int num_topk, int num_experts, int rank, int num_ranks,
                int quant_type, int group_size, bool fp8_round_scale,
                void* workspace, int num_device_sms, hipStream_t stream, int phases);
void dispatch_ll_layered_opt(void* packed_recv_x, void* packed_recv_x_scales,
              int64_t* packed_recv_src_info, float* packed_recv_weight_info, int64_t* packed_recv_layout_range,
              int* packed_recv_count,
              int* global_atomic_counter,
              int*  recv_token_unique_map,      // [num_ranks * num_max_dispatch_tokens_per_rank], init=-1
              int*  recv_token_unique_counter,
              int64_t* recv_token_meta,
              void* rdma_recv_x, int64_t* rdma_recv_count, int64_t* rdma_node_recv_flag, void* rdma_x,
              const void* x, const int64_t* topk_idx, const float* topk_weights, uint64_t* node_topk_froward_rank_mask, int* node_tokens,
              int64_t* next_clean, int num_next_clean_int, int64_t* next_clean_node_tokens, int num_next_clean_node_tokens,
              int num_tokens, int hidden, int num_max_dispatch_tokens_per_rank,
              int num_topk, int num_experts, int rank, int num_ranks, volatile uint32_t* curr_xdp_reg,
              void** nvl_buffer_ptrs, int low_latency_buffer_idx, size_t signaling_buffer_bytes_aligned,
              size_t send_buffer_bytes, size_t send_buffer_stride, size_t recv_buffer_stride,
              int quant_type, int quant_group_size, bool fp8_round_scale,
              void* workspace, int num_device_sms, hipStream_t stream, int phases,
              int num_layered_nvl_peers = NUM_MAX_NVL_PEERS);
void dispatch_ll_layered_develop_facade(void* packed_recv_x, void* packed_recv_x_scales,
              int64_t* packed_recv_src_info, float* packed_recv_weight_info, int64_t* packed_recv_layout_range,
              int* packed_recv_count,
              int* global_atomic_counter,
              int* recv_token_unique_map,
              int* recv_token_unique_counter,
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
              int low_latency_route_mode);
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
                int phases, bool zero_copy);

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
                int phases, bool zero_copy);

void combine_ll_layered_opt(void* combined_x,
                            void* rdma_recv_x, int64_t* rdma_recv_flag, int64_t* rdma_node_recv_flag, void* rdma_send_x,
                            const void* x, const int64_t* topk_idx, const float* topk_weights, const uint64_t* node_topk_froward_rank_mask, int* node_tokens,
                            const int64_t* src_info, const float* weight_info, int* recv_token_unique_counter, int64_t* recv_token_meta,
                            const int64_t* layout_range,
                            int* global_atomic_counter, int* atomic_counter_per_node,
                            int64_t* next_clean, int num_next_clean_int, int64_t* next_clean_node_tokens, int num_next_clean_node_tokens,
                            int num_combined_tokens, int hidden, int num_max_dispatch_tokens_per_rank,
                            int num_topk, int num_experts, int rank, int num_ranks, volatile uint32_t* curr_xdp_reg,
                            void** nvl_buffer_ptrs, int low_latency_buffer_idx, size_t signaling_buffer_bytes_aligned,
                            size_t send_buffer_bytes, size_t send_buffer_stride, size_t recv_buffer_stride,
                            void* workspace, int num_device_sms, int num_sms, hipStream_t stream,
                            int phases, int num_layered_nvl_peers = NUM_MAX_NVL_PEERS);
void combine_ll_layered_develop_facade(void* combined_x,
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
                            int low_latency_route_mode);
} // namespace internode_ll

} // namespace deep_ep
