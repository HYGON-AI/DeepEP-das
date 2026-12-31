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
#include "p2p_internode.hpp"

namespace shared_memory {

union MemHandle {
    hipIpcMemHandle_t    hip_ipc_mem_handle;
    hsa_ext_rpc_memory_t hsa_mem_fabric_handle;
};

constexpr size_t HANDLE_SIZE = sizeof(MemHandle);

class SharedMemoryAllocator {
public:
    explicit SharedMemoryAllocator(bool use_fabric = false) : use_fabric(use_fabric) {}

    // Returns the actually allocated size (may be rounded up for fabric handles)
    size_t malloc(void **ptr, size_t size) const;
    void free(void *ptr) const;
    void get_mem_handle(MemHandle *mem_handle, void *ptr, size_t size) const;
    void open_mem_handle(void **ptr, const MemHandle *mem_handle) const;
    void close_mem_handle(void *ptr) const;

private:
    bool use_fabric;
};

} // namespace shared_memory

namespace deep_ep {

// Bound once as a Python callable class. Returning std::function directly
// creates a new pybind11 cpp_function/function_record for every receive hook;
// some vendor pybind11 builds do not free that record's Python wrapper.
class RecvHook {
public:
    explicit RecvHook(std::function<void()> callback)
        : callback_(std::move(callback)) {}

    void operator()() const { callback_(); }

private:
    std::function<void()> callback_;
};

inline std::optional<RecvHook> make_recv_hook(bool enabled, std::function<void()> callback) {
    if (!enabled)
        return std::nullopt;
    return RecvHook(std::move(callback));
}

// The Python policy table resolves one of these modes before the call.  The
// GPU plan must never be copied to host merely to choose a path; -1 therefore
// keeps the historical environment-controlled behavior for old callers.
enum class LowLatencyRouteMode : int {
    kLegacyEnvironment = -1,
    kLayeredOpt = 0,
    // Preserve first-generation route IDs for ABI/handle compatibility.
    // Production selection no longer emits them; native routing treats them
    // as fail-closed canonical Layered Opt.
    kDevelopDense = 1,
    kDevelopSparsePeer = 2,
    kDevelopCompactDispatch = 3,
    kDevelopCompact = 4,
    kDevelopAdaptive = 5,
};

struct LayeredDevelopRuntimeConfig {
    bool environment_develop_enabled;
    bool environment_opt_enabled;

    static LayeredDevelopRuntimeConfig from_environment();
};

struct Buffer {

    // Public low-latency backend switches are process-startup contracts. Cache
    // one native snapshot per Buffer so Dispatch and Combine cannot observe
    // different environment state within the same handle lifetime.
    LayeredDevelopRuntimeConfig layered_develop_runtime_config =
        LayeredDevelopRuntimeConfig::from_environment();

private:
    // Low-latency mode buffer
    int  low_latency_buffer_idx = 0;
    int  low_latency_buffer_idx_hdp = 0;
    bool low_latency_mode       = false;
    bool rdma_atomic_set        = false;

    // NVLink Buffer
    int64_t num_nvl_bytes;
    void   *buffer_ptrs[NUM_MAX_MNNVL_PEERS] = {nullptr};
    void  **buffer_ptrs_gpu                = nullptr;

    void* nvl_buffer_ptrs[2 * NUM_MAX_MNNVL_PEERS] = {nullptr};
    void** nvl_buffer_ptrs_gpu = nullptr;

    // DUSHMEM Buffer
    int64_t num_rdma_bytes;
    void   *rdma_buffer_ptr = nullptr;
    void   *rdma_buffer_ptr_hdp = nullptr;

    // Shrink mode buffer
    bool enable_shrink = false;
    bool normal_mnnvl = false;
    bool enable_ll_layered_opt = false;
    bool enable_combine_overlap = false;
    int* mask_buffer_ptr = nullptr;
    int* sync_buffer_ptr = nullptr;
    int ll_layered_opt_token_nums_threshold = 32;
    int layered_nvl_peers = NUM_MAX_NVL_PEERS;

    // Device info and communication
    int               device_id;
    int               num_device_sms;
    int               rank, rdma_rank, nvl_rank;
    int               num_ranks, num_rdma_ranks, num_nvl_ranks;
    shared_memory::MemHandle ipc_handles[NUM_MAX_MNNVL_PEERS];

    bool is_intranode_layout() const {
        return !normal_mnnvl && num_ranks <= NUM_MAX_NVL_PEERS && num_rdma_ranks == 1 && num_nvl_ranks == num_ranks;
    }

    // Stream for communication
    TorchStream comm_stream;

    // After IPC/DUSHMEM synchronization, this flag will be true
    bool available = false;

    // Whether explicit `destroy()` is required.
    bool explicitly_destroy;
    // After `destroy()` be called, this flag will be true
    bool destroyed = false;

    // Barrier signals
    int  *barrier_signal_ptrs[NUM_MAX_MNNVL_PEERS] = {nullptr};
    int **barrier_signal_ptrs_gpu                = nullptr;

    // Workspace
    void *workspace = nullptr;
    torch::Tensor layout_scratch;
    c10::StreamId layout_stream = 0;
    unsigned long long layout_capture_id = 0;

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
    shared_memory::SharedMemoryAllocator shared_memory_allocator;

public:
    Buffer(int rank, int num_ranks, int64_t num_nvl_bytes, int64_t num_rdma_bytes,
           bool low_latency_mode, bool explicitly_destroy, bool enable_shrink, 
           bool enable_combine_overlap, bool enable_ll_layered_opt = false,
           bool reserved_layered_backend = false, int ll_layered_opt_token_nums_threshold = 32,
           bool normal_mnnvl = false);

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

    pybind11::tuple measure_low_latency_data_plane();
    float measure_low_latency_plan();

    void sync(const std::vector<int>                                &device_ids,
              const std::vector<std::optional<pybind11::bytearray>> &all_gathered_handles,
              const std::optional<pybind11::bytearray>              &root_unique_id_opt);

    void destroy();

    void get_dispatch_layout_out(const torch::Tensor &topk_idx, int num_experts,
                                 const torch::Tensor &per_rank,
                                 const std::optional<torch::Tensor> &per_rdma,
                                 const torch::Tensor &per_expert, const torch::Tensor &in_rank,
                                 bool use_layout_opt = true);

    std::tuple<torch::Tensor, std::optional<torch::Tensor>, torch::Tensor, torch::Tensor,
               std::optional<EventHandle>>
    get_dispatch_layout(const torch::Tensor &topk_idx, int num_experts,
                        std::optional<EventHandle> &previous_event, bool async,
                        bool allocate_on_comm_stream, bool use_layout_opt = true);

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
                       bool allocate_on_comm_stream,
                       // Expert-major destination scattered into directly, replacing ep_scatter.
                       // Caller-owned: the rows*topk bound (~1 GB) is too big to allocate per call.
                       const std::optional<torch::Tensor> &scatter_x,
                       const std::optional<torch::Tensor> &scatter_x_scales,
                       const std::optional<torch::Tensor> &scatter_output_index,
                       const std::optional<torch::Tensor> &scatter_m_indices,
                       // One FP32 weight per expert-major row: written alongside the row, zero on
                       // alignment padding. Rows follow `scatter_x`, so this is [scatter_rows].
                       const std::optional<torch::Tensor> &scatter_topk_weights,
                       // drop_on_overflow: scatter_x.size(0) is a fixed capacity; routes that do
                       // not fit are dropped instead of growing it. `scatter_stats` receives
                       // [4, num_local_experts] int32: first row, kept tokens, padded rows,
                       // and the pre-truncation required rows.
                       bool drop_on_overflow,
                       const std::optional<torch::Tensor> &scatter_stats);

    std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<EventHandle>>
    intranode_combine(const torch::Tensor &x, const std::optional<torch::Tensor> &topk_weights,
                      const std::optional<torch::Tensor> &bias_0,
                      const std::optional<torch::Tensor> &bias_1, const torch::Tensor &src_idx,
                      const torch::Tensor &rank_prefix_matrix,
                      const torch::Tensor &channel_prefix_matrix, const torch::Tensor &send_head,
                      const Config &config, std::optional<EventHandle> &previous_event, bool async,
                      bool allocate_on_comm_stream,
                      // Set all three to fold ep_gather into combine.
                      const std::optional<torch::Tensor> &gather_index,
                      const std::optional<torch::Tensor> &gather_topk_ids,
                      const std::optional<torch::Tensor> &gather_weights,
                      // Caller-owned outputs: written in place instead of allocated, so the
                      // returned tensors share their storage.
                      const std::optional<torch::Tensor> &out,
                      const std::optional<torch::Tensor> &out_topk_weights);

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
                       int expert_alignment, int num_worst_tokens, const Config &config,
                       std::optional<EventHandle> &previous_event, bool async,
                       bool allocate_on_comm_stream,
                       const std::optional<torch::Tensor> &scatter_x,
                       const std::optional<torch::Tensor> &scatter_output_index,
                       const std::optional<torch::Tensor> &scatter_m_indices,
                       const std::optional<torch::Tensor> &scatter_topk_weights,
                       bool drop_on_overflow,
                       const std::optional<torch::Tensor> &scatter_stats);

    std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<EventHandle>>
    internode_combine(
        const torch::Tensor &x, const std::optional<torch::Tensor> &topk_weights,
        const std::optional<torch::Tensor> &bias_0, const std::optional<torch::Tensor> &bias_1,
        const torch::Tensor &src_meta, const torch::Tensor &is_combined_token_in_rank,
        const torch::Tensor &rdma_channel_prefix_matrix, const torch::Tensor &rdma_rank_prefix_sum,
        const torch::Tensor &gbl_channel_prefix_matrix, const torch::Tensor &gbl_rank_prefix_sum,
        const torch::Tensor &combined_rdma_head, const torch::Tensor &combined_nvl_head,
        const Config &config,
        std::optional<EventHandle> &previous_event, bool async, bool allocate_on_comm_stream,
        const std::optional<torch::Tensor> &gather_index,
        const std::optional<torch::Tensor> &gather_topk_ids,
        const std::optional<torch::Tensor> &gather_weights,
        const std::optional<torch::Tensor> &out,
        const std::optional<torch::Tensor> &out_topk_weights);

    void clean_low_latency_buffer(int num_max_dispatch_tokens_per_rank, int hidden,
                                  int num_experts, int quant_group_size=0, int num_topk=8);

    std::tuple<torch::Tensor, std::optional<torch::Tensor>, torch::Tensor, torch::Tensor, std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::optional<torch::Tensor>, torch::Tensor, std::optional<EventHandle>, std::optional<RecvHook>>
    low_latency_dispatch(const torch::Tensor& x, const torch::Tensor& topk_idx, const torch::Tensor& topk_weights,
                         int num_max_dispatch_tokens_per_rank, int num_experts,
                         int quant_type, int quant_group_size, bool fp8_round_scale,
                         bool async, bool return_recv_hook, const std::optional<torch::Tensor>& x_scales = std::nullopt,
                         int low_latency_route_mode = static_cast<int>(LowLatencyRouteMode::kLegacyEnvironment));

    std::tuple<torch::Tensor, std::optional<EventHandle>, std::optional<RecvHook>>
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
