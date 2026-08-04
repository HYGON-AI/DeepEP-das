// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <pybind11/pybind11.h>
#include <pybind11/pytypes.h>
#include <torch/types.h>
#include <tuple>
#include <vector>

#include "kernels/configs.cuh"
#include "kernels/exception.cuh"
#include "config.hpp"
#include "event.hpp"

namespace deep_ep {

// The Python policy table resolves one of these modes before the call.  The
// GPU plan must never be copied to host merely to choose a path; -1 therefore
// keeps the historical environment-controlled behavior for old callers.
enum class LowLatencyRouteMode : int {
    kLegacyEnvironment = -1,
    kLayeredOpt = 0,
    // The remaining values are internal strategies of the single public
    // layered_develop backend; callers select the backend with one environment
    // variable and do not enable these strategies independently.
    kDevelopDense = 1,
    kDevelopSparsePeer = 2,
    kDevelopCompactDispatch = 3,
    kDevelopCompact = 4,
};

struct Buffer {
    EP_STATIC_ASSERT(NUM_MAX_NVL_PEERS == 8, "The number of maximum NVLink peers must be 8");

private:
    // Low-latency mode buffer
    int  low_latency_buffer_idx = 0;
    int  low_latency_buffer_idx_hdp = 0;
    bool low_latency_mode       = false;

    // MoriEP low-latency layered runtime state
    int mori_num_tokens = 0;
    int mori_hidden = 0;
    int mori_num_topk = 0;
    int mori_num_local_experts = 0;
    int mori_num_experts = 0;
    int mori_num_max_dispatch_tokens_per_rank = 0;
    int mori_scale_dim = 0;
    int mori_scale_bytes = 0;
    int mori_gpu_per_node = NUM_MAX_NVL_PEERS;
    int mori_num_nodes = 0;
    int mori_num_qps_per_rank = 4;
    int64_t* mori_disp_dest_tok_id_map = nullptr;
    int64_t* mori_inter_node_disp_send_map = nullptr;
    int64_t* mori_inter_node_disp_dest_tok_id_map = nullptr;
    int64_t* mori_disp_tok_to_ep_slot_map = nullptr;
    index_t* mori_block_flag_counter = nullptr;
    index_t* mori_dest_pe_token_counter = nullptr;
    int64_t* mori_inter_node_blocks_barrier = nullptr;
    index_t* mori_total_recv_token_num = nullptr;
    int64_t* mori_cross_device_barrier_flag = nullptr;
    int64_t* mori_dispatch_grid_barrier = nullptr;
    int64_t* mori_combine_grid_barrier = nullptr;
    int64_t* mori_inter_node_chunk_flag_combine = nullptr;
    int* mori_standard_packed_recv_count = nullptr;
    void ensure_moriep_low_latency_state(int num_max_dispatch_tokens_per_rank, int hidden, int num_topk, int num_experts, int scale_dim, int scale_bytes);
    void destroy_moriep_low_latency_state();

    // NVLink Buffer
    int64_t num_nvl_bytes;
    void   *buffer_ptrs[NUM_MAX_NVL_PEERS] = {nullptr};
    void  **buffer_ptrs_gpu                = nullptr;

    void* nvl_buffer_ptrs[2 * NUM_MAX_NVL_PEERS] = {nullptr};
    void** nvl_buffer_ptrs_gpu = nullptr;

    // DUSHMEM Buffer
    int64_t num_rdma_bytes;
    void   *rdma_buffer_ptr = nullptr;
    void   *rdma_buffer_ptr_hdp = nullptr;

    // Shrink mode buffer
    bool enable_shrink = false;
    bool enable_ll_layered_opt = false;
    bool enable_combine_overlap = false;
    bool enable_ll_layered = false;
    int* mask_buffer_ptr = nullptr;
    int* sync_buffer_ptr = nullptr;
    int ll_layered_opt_token_nums_threshold = 32;

    // Device info and communication
    int               device_id;
    int               num_device_sms;
    int               rank, rdma_rank, nvl_rank;
    int               num_ranks, num_rdma_ranks, num_nvl_ranks;
    hipIpcMemHandle_t ipc_handles[NUM_MAX_NVL_PEERS];

    // Stream for communication
    at::hip::HIPStreamMasqueradingAsCUDA comm_stream;

    // After IPC/DUSHMEM synchronization, this flag will be true
    bool available = false;

    // Whether explicit `destroy()` is required.
    bool explicitly_destroy;
    // After `destroy()` be called, this flag will be true
    bool destroyed = false;

    // Barrier signals
    int  *barrier_signal_ptrs[NUM_MAX_NVL_PEERS] = {nullptr};
    int **barrier_signal_ptrs_gpu                = nullptr;

    // Workspace
    void *workspace = nullptr;

    // Host-side MoE info
    volatile int *moe_recv_counter        = nullptr;
    int          *moe_recv_counter_mapped = nullptr;

    // Host-side expert-level MoE info
    volatile int *moe_recv_expert_counter        = nullptr;
    int          *moe_recv_expert_counter_mapped = nullptr;

    // Host-side RDMA-level MoE info
    volatile int *moe_recv_rdma_counter        = nullptr;
    int          *moe_recv_rdma_counter_mapped = nullptr;

    volatile uint32_t* curr_xdp_reg = nullptr;

public:
    Buffer(int rank, int num_ranks, int64_t num_nvl_bytes, int64_t num_rdma_bytes,
           bool low_latency_mode, bool explicitly_destroy, bool enable_shrink, 
           bool enable_combine_overlap, bool enable_ll_layered_opt = false, bool enable_ll_layered = false, int ll_layered_opt_token_nums_threshold = 32);

    ~Buffer() noexcept(false);

    bool is_available() const;

    bool is_internode_available() const;

    int get_num_rdma_ranks() const;

    int get_rdma_rank() const;

    int get_root_rdma_rank(bool global) const;

    int get_local_device_id() const;

    pybind11::bytearray get_local_ipc_handle() const;

    pybind11::bytearray get_local_dushmem_unique_id() const;

    torch::Tensor get_local_buffer_tensor(const pybind11::object &dtype, int64_t offset,
                                          bool use_rdma_buffer) const;

    torch::Stream get_comm_stream() const;

    void sync(const std::vector<int>                                &device_ids,
              const std::vector<std::optional<pybind11::bytearray>> &all_gathered_handles,
              const std::optional<pybind11::bytearray>              &root_unique_id_opt);

    void destroy();

    std::tuple<torch::Tensor, std::optional<torch::Tensor>, torch::Tensor, torch::Tensor,
               std::optional<EventHandle>>
    get_dispatch_layout(const torch::Tensor &topk_idx, int num_experts,
                        std::optional<EventHandle> &previous_event, bool async,
                        bool allocate_on_comm_stream);

    std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<torch::Tensor>,
               std::optional<torch::Tensor>, std::vector<int>, torch::Tensor, torch::Tensor,
               torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
               std::optional<EventHandle>>
    intranode_dispatch(const torch::Tensor &x, const std::optional<torch::Tensor> &x_scales,
                       const std::optional<torch::Tensor> &topk_idx,
                       const std::optional<torch::Tensor> &topk_weights,
                       const std::optional<torch::Tensor> &num_tokens_per_rank,
                       const torch::Tensor                &is_token_in_rank,
                       const std::optional<torch::Tensor> &num_tokens_per_expert,
                       int                                 cached_num_recv_tokens,
                       const std::optional<torch::Tensor> &cached_rank_prefix_matrix,
                       const std::optional<torch::Tensor> &cached_channel_prefix_matrix,
                       int expert_alignment, int num_worst_tokens, const Config &config,
                       std::optional<EventHandle> &previous_event, bool async,
                       bool allocate_on_comm_stream);

    std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<EventHandle>>
    intranode_combine(const torch::Tensor &x, const std::optional<torch::Tensor> &topk_weights,
                      const std::optional<torch::Tensor> &bias_0,
                      const std::optional<torch::Tensor> &bias_1, const torch::Tensor &src_idx,
                      const torch::Tensor &rank_prefix_matrix,
                      const torch::Tensor &channel_prefix_matrix, const torch::Tensor &send_head,
                      const Config &config, std::optional<EventHandle> &previous_event, bool async,
                      bool allocate_on_comm_stream);

    std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<torch::Tensor>,
               std::optional<torch::Tensor>, std::vector<int>, torch::Tensor, torch::Tensor,
               std::optional<torch::Tensor>, torch::Tensor, std::optional<torch::Tensor>,
               torch::Tensor, std::optional<torch::Tensor>, std::optional<torch::Tensor>,
               std::optional<torch::Tensor>, std::optional<EventHandle>>
    internode_dispatch(const torch::Tensor &x, const std::optional<torch::Tensor> &x_scales,
                       const std::optional<torch::Tensor> &topk_idx,
                       const std::optional<torch::Tensor> &topk_weights,
                       const std::optional<torch::Tensor> &num_tokens_per_rank,
                       const std::optional<torch::Tensor> &num_tokens_per_rdma_rank,
                       const torch::Tensor                &is_token_in_rank,
                       const std::optional<torch::Tensor> &num_tokens_per_expert,
                       int cached_num_recv_tokens, int cached_num_rdma_recv_tokens,
                       const std::optional<torch::Tensor> &cached_rdma_channel_prefix_matrix,
                       const std::optional<torch::Tensor> &cached_recv_rdma_rank_prefix_sum,
                       const std::optional<torch::Tensor> &cached_gbl_channel_prefix_matrix,
                       const std::optional<torch::Tensor> &cached_recv_gbl_rank_prefix_sum,
                       int expert_alignment, const Config &config,
                       std::optional<EventHandle> &previous_event, bool async,
                       bool allocate_on_comm_stream);

    std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<EventHandle>>
    internode_combine(
        const torch::Tensor &x, const std::optional<torch::Tensor> &topk_weights,
        const std::optional<torch::Tensor> &bias_0, const std::optional<torch::Tensor> &bias_1,
        const torch::Tensor &src_meta, const torch::Tensor &is_combined_token_in_rank,
        const torch::Tensor &rdma_channel_prefix_matrix, const torch::Tensor &rdma_rank_prefix_sum,
        const torch::Tensor &gbl_channel_prefix_matrix, const torch::Tensor &combined_rdma_head,
        const torch::Tensor &combined_nvl_head, const Config &config,
        std::optional<EventHandle> &previous_event, bool async, bool allocate_on_comm_stream);

    void clean_low_latency_buffer(int num_max_dispatch_tokens_per_rank, int hidden,
                                  int num_experts, int quant_group_size=0);

    std::tuple<torch::Tensor, std::optional<torch::Tensor>, torch::Tensor, torch::Tensor, std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::optional<torch::Tensor>, torch::Tensor, std::optional<EventHandle>, std::optional<std::function<void()>>>
    low_latency_dispatch(const torch::Tensor& x, const torch::Tensor& topk_idx, const torch::Tensor& topk_weights,
                         int num_max_dispatch_tokens_per_rank, int num_experts,
                         int quant_type, int quant_group_size, bool fp8_round_scale,
                         bool async, bool return_recv_hook, const std::optional<torch::Tensor>& x_scales = std::nullopt,
                         int low_latency_route_mode = static_cast<int>(LowLatencyRouteMode::kLegacyEnvironment));

    std::tuple<torch::Tensor, std::optional<EventHandle>, std::optional<std::function<void()>>>
    low_latency_combine(const torch::Tensor& x, const torch::Tensor& topk_idx, const torch::Tensor& topk_weights,
                        const torch::Tensor& src_info, const std::optional<torch::Tensor>& weight_info, const std::optional<torch::Tensor>& token_unique_counter, const std::optional<torch::Tensor>& token_meta,
                        const std::optional<torch::Tensor>& other_node_topk_idx, const std::optional<torch::Tensor>& node_tokens,
                        const torch::Tensor& layout_range,
                        const std::optional<torch::Tensor>& packed_recv_count,
                        const std::optional<torch::Tensor>& comp_signal,
                        int block_m, int threshold, int num_sms,
                        const std::optional<torch::Tensor>& combine_wait_recv_cost_stats,
                        int num_max_dispatch_tokens_per_rank, int num_experts,
                        bool use_logfmt,
                        bool zero_copy, bool async, bool return_recv_hook,
                        const std::optional<torch::Tensor>& out = std::nullopt,
                        int low_latency_route_mode = static_cast<int>(LowLatencyRouteMode::kLegacyEnvironment));

    torch::Tensor get_next_low_latency_combine_buffer(int num_max_dispatch_tokens_per_rank, int hidden, int num_experts);
};

} // namespace deep_ep
