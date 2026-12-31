// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include <ATen/dtk_macros.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/HIPDataType.h>
#include <chrono>
#include <cstdlib>
#include <hip/hip_runtime.h>
#include <pybind11/functional.h>
#include <torch/python.h>

#include "kernels/api.cuh"
#include "kernels/configs.cuh"
#include "deep_ep.hpp"

namespace shared_memory {

size_t SharedMemoryAllocator::malloc(void **ptr, size_t size) const {
    if (use_fabric) {
        // HSA fabric handles require 2 MiB granularity, the exported size must match
        constexpr size_t kAlignment = 2 * 1024 * 1024;
        size = (size + kAlignment - 1) & ~(kAlignment - 1);
        CUDA_CHECK(hipExtMallocWithFlags(ptr, size, hipDeviceMallocFinegrained));
        return size;
    }
    CUDA_CHECK(hipExtMallocWithFlags(ptr, size, hipDeviceMallocUncached));
    return size;
}

void SharedMemoryAllocator::free(void *ptr) const {
    CUDA_CHECK(hipFree(ptr));
}

void SharedMemoryAllocator::get_mem_handle(MemHandle *mem_handle, void *ptr, size_t size) const {
    if (use_fabric) {
        CUDA_CHECK(deep_ep::p2p::p2pExportInterNodeBuffer(ptr, size, &mem_handle->hsa_mem_fabric_handle));
        return;
    }
    CUDA_CHECK(hipIpcGetMemHandle(&mem_handle->hip_ipc_mem_handle, ptr));
}

void SharedMemoryAllocator::open_mem_handle(void **ptr, const MemHandle *mem_handle) const {
    if (use_fabric) {
        int device_id = 0;
        CUDA_CHECK(hipGetDevice(&device_id));
        CUDA_CHECK(deep_ep::p2p::p2pImportInterNodeBuffer(&mem_handle->hsa_mem_fabric_handle, device_id, ptr));
        return;
    }
    CUDA_CHECK(hipIpcOpenMemHandle(ptr, mem_handle->hip_ipc_mem_handle,
                                   hipIpcMemLazyEnablePeerAccess));
}

void SharedMemoryAllocator::close_mem_handle(void *ptr) const {
    if (use_fabric) {
        CUDA_CHECK(deep_ep::p2p::p2pFreeInterNodeBuffer(ptr));
        return;
    }
    CUDA_CHECK(hipIpcCloseMemHandle(ptr));
}

} // namespace shared_memory

namespace deep_ep {

LayeredDevelopRuntimeConfig LayeredDevelopRuntimeConfig::from_environment() {
    const auto read_bool = [](const char* name) {
        const char* raw = std::getenv(name);
        if (raw == nullptr)
            return false;

        std::string value(raw);
        for (auto& ch : value) {
            if (ch >= 'A' && ch <= 'Z')
                ch = static_cast<char>(ch - 'A' + 'a');
        }
        if (value == "1" || value == "true" || value == "t" ||
            value == "yes" || value == "y" || value == "on")
            return true;
        if (value.empty() || value == "0" || value == "false" ||
            value == "f" || value == "no" || value == "n" ||
            value == "off")
            return false;
        EP_HOST_ASSERT(false &&
                       "invalid boolean low-latency environment value");
        return false;
    };

    return {
        read_bool("DEEPEP_ENABLE_LL_LAYERED_DEVELOP"),
        read_bool("DEEPEP_ENABLE_LL_LAYERED_OPT"),
    };
}

namespace {

int get_layered_nvl_peers() {
    const char* enabled = std::getenv("ROCSHMEM_IPC_MNVL");
    if (enabled == nullptr || std::string(enabled) != "1")
        return NUM_MAX_NVL_PEERS;
    const char* raw = std::getenv("ROCSHMEM_IPC_MNVL_NPES");
    const int peers = raw == nullptr ? 32 : std::atoi(raw);
    EP_HOST_ASSERT(peers == 4 || peers == 16 || peers == 32 || peers == 40);
    EP_HOST_ASSERT(peers <= NUM_MAX_MNNVL_PEERS);
    return peers;
}

bool is_valid_low_latency_route_mode(int mode) {
    return mode >= static_cast<int>(LowLatencyRouteMode::kLegacyEnvironment) &&
           mode <= static_cast<int>(LowLatencyRouteMode::kDevelopAdaptive);
}

struct LayeredDevelopRouteDecision {
    bool enabled;
    int backend_route_mode;
};

bool route_mode_uses_develop(int mode) {
    return mode == static_cast<int>(LowLatencyRouteMode::kDevelopAdaptive);
}

LayeredDevelopRouteDecision resolve_layered_develop_route(
        int route_mode,
        const LayeredDevelopRuntimeConfig& runtime_config) {
    const bool route_override =
        route_mode != static_cast<int>(LowLatencyRouteMode::kLegacyEnvironment);
    const bool enabled = route_override
        ? route_mode_uses_develop(route_mode)
        : (runtime_config.environment_develop_enabled &&
           !runtime_config.environment_opt_enabled);
    if (!enabled)
        return {false, route_mode};

    return {
        true,
        static_cast<int>(LowLatencyRouteMode::kDevelopAdaptive),
    };
}

} // namespace

Buffer::Buffer(int rank, int num_ranks, int64_t num_nvl_bytes, int64_t num_rdma_bytes,
               bool low_latency_mode, bool explicitly_destroy, bool enable_shrink, 
               bool enable_combine_overlap, bool enable_ll_layered_opt,
               bool reserved_layered_backend, int ll_layered_opt_token_nums_threshold,
               bool normal_mnnvl)
    : rank(rank), num_ranks(num_ranks), num_nvl_bytes(num_nvl_bytes),
      num_rdma_bytes(num_rdma_bytes), low_latency_mode(low_latency_mode),
      explicitly_destroy(explicitly_destroy),
      enable_shrink(enable_shrink),
      enable_combine_overlap(enable_combine_overlap),
      enable_ll_layered_opt(enable_ll_layered_opt),
      ll_layered_opt_token_nums_threshold(ll_layered_opt_token_nums_threshold),
      normal_mnnvl(normal_mnnvl),
      layered_nvl_peers(std::min(get_layered_nvl_peers(), num_ranks)),
      shared_memory_allocator(normal_mnnvl),
      comm_stream(make_comm_stream()) {
    (void)reserved_layered_backend;

    EP_HOST_ASSERT(enable_shrink == false);

    // Common checks
    EP_HOST_ASSERT(num_nvl_bytes % NUM_BUFFER_ALIGNMENT_BYTES == 0 and
                       (normal_mnnvl or (num_nvl_bytes <= std::numeric_limits<int>::max() or num_rdma_bytes == 0)));
    EP_HOST_ASSERT(num_rdma_bytes % NUM_BUFFER_ALIGNMENT_BYTES == 0 and
                       (normal_mnnvl or (low_latency_mode or num_rdma_bytes <= std::numeric_limits<int>::max())));
    EP_HOST_ASSERT(0 <= rank and rank < num_ranks and
                       (normal_mnnvl or num_ranks <= NUM_MAX_NVL_PEERS * NUM_MAX_RDMA_PEERS or low_latency_mode));
    const int nvl_peer_width = low_latency_mode ? layered_nvl_peers : NUM_MAX_NVL_PEERS;
    EP_HOST_ASSERT(normal_mnnvl or num_ranks < nvl_peer_width or num_ranks % nvl_peer_width == 0);
    EP_HOST_ASSERT(not (low_latency_mode and enable_ll_layered_opt and num_ranks <= layered_nvl_peers) &&
                   "layered low-latency requires more than one IPC peer group");
    EP_HOST_ASSERT(not normal_mnnvl or num_ranks == 2 or num_ranks == 4 or num_ranks == 8 or
                   num_ranks == 16 or num_ranks == 32 or num_ranks == 40);
    if (num_rdma_bytes > 0 and not normal_mnnvl)
        EP_HOST_ASSERT(num_ranks > NUM_MAX_NVL_PEERS or low_latency_mode);

    // Get ranks
    CUDA_CHECK(hipGetDevice(&device_id));

    // `barrier_block` protocol: store-only epochs avoid remote P2P atomics, which some platforms
    // drop between GPU groups (e.g. HSL groups bridged over PCIe across root complexes)
    {
        const char* env = std::getenv("DEEPEP_STORE_ONLY_BARRIER");
        const bool store_only = env != nullptr and std::string(env) != "0" and std::string(env) != "";
        intranode::set_store_only_barrier(store_only);
    }
    if (normal_mnnvl) {
        rdma_rank = 0;
        nvl_rank = rank;
        num_rdma_ranks = 1;
        num_nvl_ranks = num_ranks;
    } else {
        rdma_rank = rank / nvl_peer_width;
        nvl_rank = rank % nvl_peer_width;
        num_rdma_ranks = ::max(1, num_ranks / nvl_peer_width);
        num_nvl_ranks  = ::min(num_ranks, nvl_peer_width);
    }
#ifdef DISABLE_ROCSHMEM
    EP_HOST_ASSERT(num_rdma_ranks == 1 and not low_latency_mode and
                       "rocSHMEM is disabled during compilation, please install rocSHMEM by "
                       "following docs/install_dependencies.md");
#endif
    // Keep eight slots for ordinary nodes; low-latency IPC reserves the full peer capacity.
    const int64_t num_ptr_slots            = normal_mnnvl ? num_nvl_ranks :
                                             low_latency_mode ? NUM_MAX_MNNVL_PEERS :
                                             NUM_MAX_NVL_PEERS;
    const int64_t barrier_signal_bytes     = num_ptr_slots * sizeof(int);
    const int64_t buffer_ptr_bytes         = num_ptr_slots * sizeof(void *);
    const int64_t barrier_signal_ptr_bytes = num_ptr_slots * sizeof(int *);
    // Get device info
    hipDeviceProp_t device_prop = {};
    CUDA_CHECK(hipGetDeviceProperties(&device_prop, device_id));
    num_device_sms = device_prop.multiProcessorCount;

    if (num_nvl_bytes > 0) {
        // Local IPC: alloc local memory and set local IPC handles
        const auto allocation_bytes = num_nvl_bytes + barrier_signal_bytes + buffer_ptr_bytes +
                                      barrier_signal_ptr_bytes;
        const auto allocated_bytes =
            shared_memory_allocator.malloc(&buffer_ptrs[nvl_rank], allocation_bytes);
        shared_memory_allocator.get_mem_handle(&ipc_handles[nvl_rank], buffer_ptrs[nvl_rank],
                                               allocated_bytes);
        buffer_ptrs_gpu = reinterpret_cast<void **>(static_cast<uint8_t *>(buffer_ptrs[nvl_rank]) +
                                                    num_nvl_bytes + barrier_signal_bytes);

        // Set barrier signals
        barrier_signal_ptrs[nvl_rank] =
            reinterpret_cast<int *>(static_cast<uint8_t *>(buffer_ptrs[nvl_rank]) + num_nvl_bytes);
        barrier_signal_ptrs_gpu =
            reinterpret_cast<int **>(static_cast<uint8_t *>(buffer_ptrs[nvl_rank]) + num_nvl_bytes +
                                     barrier_signal_bytes + buffer_ptr_bytes);

        // No need to synchronize, will do a full device sync during `sync`
        CUDA_CHECK(
            hipMemsetAsync(barrier_signal_ptrs[nvl_rank], 0, barrier_signal_bytes, comm_stream));
    }

    // Create 32 MiB workspace
    CUDA_CHECK(hipExtMallocWithFlags(&workspace, NUM_WORKSPACE_BYTES, hipDeviceMallocUncached));
    CUDA_CHECK(hipMemsetAsync(workspace, 0, NUM_WORKSPACE_BYTES, comm_stream));

    // MoE counter
    CUDA_CHECK(hipHostMalloc(&moe_recv_counter, sizeof(int64_t), hipHostMallocMapped));
    CUDA_CHECK(
        hipHostGetDevicePointer(reinterpret_cast<void **>(&moe_recv_counter_mapped),
                                const_cast<int *>(moe_recv_counter), 0));
    *moe_recv_counter = -1;

    // MoE expert-level counter
    CUDA_CHECK(hipHostMalloc(&moe_recv_expert_counter,
                                         sizeof(int) * NUM_MAX_LOCAL_EXPERTS, hipHostMallocMapped));
    CUDA_CHECK(
        hipHostGetDevicePointer(reinterpret_cast<void **>(&moe_recv_expert_counter_mapped),
                                const_cast<int *>(moe_recv_expert_counter), 0));
    for (int i = 0; i < NUM_MAX_LOCAL_EXPERTS; ++i)
        moe_recv_expert_counter[i] = -1;

    // MoE RDMA-level counter
    if (num_rdma_ranks > 0) {
        CUDA_CHECK(
            hipHostMalloc(&moe_recv_rdma_counter, sizeof(int), hipHostMallocMapped));
        CUDA_CHECK(
            hipHostGetDevicePointer(reinterpret_cast<void **>(&moe_recv_rdma_counter_mapped),
                                    const_cast<int *>(moe_recv_rdma_counter), 0));
        *moe_recv_rdma_counter = -1;
    }

    // CUDA_CHECK(hipDeviceGetAttribute((int*)&curr_xdp_reg, hipDeviceAttributeXdpMemFlushCntl, device_id));
}

Buffer::~Buffer() noexcept(false) {
    if (not explicitly_destroy) {
        destroy();
    } else if (not destroyed) {
        printf("WARNING: destroy() was not called before DeepEP buffer destruction, which can leak "
               "resources.\n");
        fflush(stdout);
    }
}

bool Buffer::is_available() const {
    return available;
}

bool Buffer::is_internode_available() const {
    if (normal_mnnvl)
        return false;
    return is_available() and num_ranks > NUM_MAX_NVL_PEERS;
}

int Buffer::get_num_rdma_ranks() const {
    return num_rdma_ranks;
}

int Buffer::get_rdma_rank() const {
    return rdma_rank;
}

int Buffer::get_root_rdma_rank(bool global) const {
    return global ? nvl_rank : 0;
}

int Buffer::get_local_device_id() const {
    return device_id;
}

pybind11::bytearray Buffer::get_local_ipc_handle() const {
    const auto handle_size = normal_mnnvl ? shared_memory::HANDLE_SIZE : HIP_IPC_HANDLE_SIZE;
    return {reinterpret_cast<const char *>(&ipc_handles[nvl_rank]), handle_size};
}

pybind11::bytearray Buffer::get_local_dushmem_unique_id() const {
#ifndef DISABLE_ROCSHMEM
    EP_HOST_ASSERT(rdma_rank == 0 and "Only RDMA rank 0 can get ROCSHMEM unique ID");
    auto unique_id = internode::get_unique_id();
    return {reinterpret_cast<const char *>(unique_id.data()), unique_id.size()};
#else
    EP_HOST_ASSERT(false and "rocSHMEM is disabled during compilation, please install rocSHMEM by "
                              "following docs/install_dependencies.md");
#endif
}

torch::Tensor Buffer::get_local_buffer_tensor(const pybind11::object &dtype, int64_t offset,
                                              bool use_rdma_buffer) const {
    torch::ScalarType casted_dtype  = torch::python::detail::py_object_to_dtype(dtype);
    auto              element_bytes = static_cast<int64_t>(elementSize(casted_dtype));
    auto              base_ptr =
        static_cast<uint8_t *>(use_rdma_buffer ? rdma_buffer_ptr : buffer_ptrs[nvl_rank]) + offset;
    auto num_bytes = use_rdma_buffer ? num_rdma_bytes : num_nvl_bytes;
    return torch::from_blob(base_ptr, num_bytes / element_bytes,
                            torch::TensorOptions().dtype(casted_dtype).device(at::kCUDA));
}

torch::Stream Buffer::get_comm_stream() const {
    return comm_stream;
}

#ifndef DISABLE_ROCSHMEM
pybind11::tuple Buffer::measure_low_latency_data_plane() {
    EP_HOST_ASSERT(low_latency_mode && available);
    const auto measured = internode_ll::measure_layered_data_plane(
        rdma_buffer_ptr, rdma_buffer_ptr_hdp,
        static_cast<size_t>(num_rdma_bytes), workspace, rank, num_ranks,
        comm_stream);
    return pybind11::make_tuple(
        measured.valid, measured.notify_us, measured.transfer_fixed_us,
        measured.transfer_gbps, measured.uncertainty_us,
        measured.small_us, measured.large_us);
}

float Buffer::measure_low_latency_plan() {
    EP_HOST_ASSERT(low_latency_mode && available);
    return internode_ll::measure_layered_plan(
        rank, num_ranks, num_device_sms, comm_stream);
}

#endif

void Buffer::destroy() {
    EP_HOST_ASSERT(not destroyed);

    // Synchronize
    CUDA_CHECK(hipDeviceSynchronize());

    if (num_nvl_bytes > 0) {
        // Barrier
        intranode::barrier(barrier_signal_ptrs_gpu, nvl_rank, num_nvl_ranks,
                                                  comm_stream);
        CUDA_CHECK(hipDeviceSynchronize());

        // Close remote IPC
        if (is_available()) {
            for (int i = 0; i < num_nvl_ranks; ++i)
                if (i != nvl_rank)
                    shared_memory_allocator.close_mem_handle(buffer_ptrs[i]);
        }

        // Free local buffer and error flag
        shared_memory_allocator.free(buffer_ptrs[nvl_rank]);
    }
    if (nvl_buffer_ptrs_gpu != nullptr) {
        CUDA_CHECK(hipFree(nvl_buffer_ptrs_gpu));
        nvl_buffer_ptrs_gpu = nullptr;
    }

    // Free ROCSHMEM
#ifndef DISABLE_ROCSHMEM
    if (is_available() and num_rdma_bytes > 0) {
        CUDA_CHECK(hipDeviceSynchronize());
        internode::barrier();
        internode::free(rdma_buffer_ptr, rdma_buffer_ptr_hdp);
        internode::finalize();
    }
#endif

    // Free workspace and MoE counter
    layout_scratch.reset();
    CUDA_CHECK(hipFree(workspace));
    CUDA_CHECK(hipFreeHost(const_cast<int *>(moe_recv_counter)));

    // Free chunked mode staffs
    CUDA_CHECK(hipFreeHost(const_cast<int *>(moe_recv_expert_counter)));

    destroyed = true;
    available = false;
}

void Buffer::sync(const std::vector<int>                                &device_ids,
                  const std::vector<std::optional<pybind11::bytearray>> &all_gathered_handles,
                  const std::optional<pybind11::bytearray>              &root_unique_id_opt) {
    EP_HOST_ASSERT(not is_available());

    // Sync IPC handles
    if (num_nvl_bytes > 0) {
        EP_HOST_ASSERT(num_ranks == device_ids.size());
        EP_HOST_ASSERT(device_ids.size() == all_gathered_handles.size());
        const int offset = normal_mnnvl ? 0 : rdma_rank * num_nvl_ranks;
        const size_t handle_size = normal_mnnvl ? shared_memory::HANDLE_SIZE : HIP_IPC_HANDLE_SIZE;
        for (int i = 0; i < num_nvl_ranks; ++i) {
            EP_HOST_ASSERT(all_gathered_handles[offset + i].has_value());
            auto handle_str = std::string(all_gathered_handles[offset + i].value());
            EP_HOST_ASSERT(handle_str.size() == handle_size);
            if (offset + i != rank) {
                std::memcpy(&ipc_handles[i], handle_str.c_str(), handle_size);
                shared_memory_allocator.open_mem_handle(&buffer_ptrs[i], &ipc_handles[i]);
                barrier_signal_ptrs[i] =
                    reinterpret_cast<int *>(static_cast<uint8_t *>(buffer_ptrs[i]) + num_nvl_bytes);
            } else {
                EP_HOST_ASSERT(std::memcmp(&ipc_handles[i], handle_str.c_str(), handle_size) == 0);
            }
        }

        // Copy all buffer and barrier signal pointers to GPU
        // NOTES: must match `num_ptr_slots` in the constructor
        const int pointer_count = normal_mnnvl ? num_nvl_ranks :
                                  low_latency_mode ? NUM_MAX_MNNVL_PEERS :
                                  NUM_MAX_NVL_PEERS;
        CUDA_CHECK(hipMemcpy(buffer_ptrs_gpu, buffer_ptrs,
                                         sizeof(void *) * pointer_count,
                                         hipMemcpyHostToDevice));
        CUDA_CHECK(hipMemcpy(barrier_signal_ptrs_gpu, barrier_signal_ptrs,
                                         sizeof(int *) * pointer_count, hipMemcpyHostToDevice));
        CUDA_CHECK(hipDeviceSynchronize());
    }

#ifndef DISABLE_ROCSHMEM

    // Sync ROCSHMEM handles and allocate memory
    if (num_rdma_bytes > 0) {
        // Initialize ROCSHMEM
        EP_HOST_ASSERT(root_unique_id_opt.has_value());
        std::vector<uint8_t> root_unique_id(root_unique_id_opt->size());
        auto root_unique_id_str = root_unique_id_opt->cast<std::string>();
        std::memcpy(root_unique_id.data(), root_unique_id_str.c_str(), root_unique_id_opt->size());
        auto dushmem_rank      = low_latency_mode ? rank : rdma_rank;
        auto num_dushmem_ranks = low_latency_mode ? num_ranks : num_rdma_ranks;
        EP_HOST_ASSERT(dushmem_rank == internode::init(
            root_unique_id, dushmem_rank, num_dushmem_ranks, low_latency_mode,
            layered_nvl_peers));
        internode::barrier();
#if defined(DEEPEP_NO_RDMA_ATOMIC)
        rdma_atomic_set = true;
#else
        rdma_atomic_set = !internode::has_rdma_atomic();
#endif

        // Allocate
        std::pair<void*, void*> result = internode::alloc(num_rdma_bytes, NUM_BUFFER_ALIGNMENT_BYTES);
        rdma_buffer_ptr = result.first;
        rdma_buffer_ptr_hdp = result.second;

        auto hip_check = hipMemset(rdma_buffer_ptr, 0, num_rdma_bytes);
        if(hip_check != hipSuccess) {
            printf("Error in hipMemset. Perhaps the value of ROCSHMEM_HEAP_SIZE needs to be greater than num_rdma_bytes(%ld)\n", num_rdma_bytes);
            CUDA_CHECK(hip_check);
        }
        hip_check = hipMemset(rdma_buffer_ptr_hdp, 0, num_rdma_bytes);
        if(hip_check != hipSuccess) {
            printf("Error in hipMemset. Perhaps the value of ROCSHMEM_HEAP_SIZE needs to be greater than num_rdma_bytes(%ld)\n", num_rdma_bytes);
            CUDA_CHECK(hip_check);
        }

        if (low_latency_mode) {
            const int local_base_rank = (rank / layered_nvl_peers) * layered_nvl_peers;
            const int hdp_offset = layered_nvl_peers == NUM_MAX_NVL_PEERS ?
                                   NUM_MAX_NVL_PEERS : NUM_MAX_MNNVL_PEERS;
            for (int i = 0; i < NUM_MAX_MNNVL_PEERS; ++i) {
                const int peer_rank = local_base_rank + i;
                if (i < layered_nvl_peers && peer_rank < num_ranks) {
                    nvl_buffer_ptrs[i] = internode::ptr(rdma_buffer_ptr, peer_rank);
                    nvl_buffer_ptrs[hdp_offset + i] = internode::ptr_hdp(rdma_buffer_ptr_hdp, peer_rank);
                }
            }
            CUDA_CHECK(hipMalloc(reinterpret_cast<void**>(&nvl_buffer_ptrs_gpu),
                                 sizeof(void*) * 2 * NUM_MAX_MNNVL_PEERS));
            CUDA_CHECK(hipMemcpy(nvl_buffer_ptrs_gpu, nvl_buffer_ptrs,
                                 sizeof(void*) * 2 * NUM_MAX_MNNVL_PEERS, hipMemcpyHostToDevice));
        }

        // Barrier
        internode::barrier();
        CUDA_CHECK(hipDeviceSynchronize());
    }
#endif
    // Ready to use
    available = true;
}

// This entry point runs entirely on the current stream. Caller-owned outputs
// avoid allocation without silently overwriting tensors returned by earlier calls.
void Buffer::get_dispatch_layout_out(const torch::Tensor &topk_idx, int num_experts,
                                     const torch::Tensor &per_rank,
                                     const std::optional<torch::Tensor> &per_rdma,
                                     const torch::Tensor &per_expert, const torch::Tensor &in_rank,
                                     bool use_layout_opt) {
    const auto stream = get_current_torch_stream();
    EP_HOST_ASSERT(!destroyed && stream.device_index() == device_id);
    EP_HOST_ASSERT(topk_idx.is_cuda() && topk_idx.get_device() == device_id);
    EP_HOST_ASSERT(topk_idx.dim() == 2 && topk_idx.is_contiguous() && num_experts > 0);
    EP_HOST_ASSERT(num_experts % num_ranks == 0 && "num_experts must be divisible by num_ranks");
    EP_HOST_ASSERT(topk_idx.scalar_type() == torch::kInt64);
    EP_HOST_ASSERT(is_intranode_layout() && "get_dispatch_layout_out requires a single intranode IPC group");
    EP_HOST_ASSERT(!per_rdma.has_value() && "intranode layout does not accept RDMA counts");
    const int tokens = static_cast<int>(topk_idx.size(0));
    auto check = [&](const torch::Tensor &t, at::ScalarType type, at::IntArrayRef shape) {
        EP_HOST_ASSERT(t.device() == topk_idx.device() && t.scalar_type() == type);
        EP_HOST_ASSERT(t.is_contiguous() && t.sizes() == shape);
        at::assert_no_overlap(topk_idx, t);
    };
    check(per_rank, torch::kInt32, {num_ranks});
    check(per_expert, torch::kInt32, {num_experts});
    check(in_rank, torch::kBool, {tokens, num_ranks});
    at::assert_no_overlap(per_rank, per_expert);
    at::assert_no_overlap(per_rank, in_rank);
    at::assert_no_overlap(per_expert, in_rank);

    // Retain only the last (stream, capture) workspace. The PyTorch allocator
    // retires old tensors on their allocation stream; captured allocations
    // belong to the graph pool. Never share a counter with another stream or
    // capture. A multi-layer graph needs just one initial zero, not one per layer.
    int64_t *scratch = nullptr;
    if (use_layout_opt && layout::use_histogram(num_ranks, num_experts) && tokens > layout::kHistogramThreads) {
        const int size = num_experts + num_ranks;
        hipStreamCaptureStatus status;
        unsigned long long capture_id = 0;
        CUDA_CHECK(hipStreamGetCaptureInfo(stream, &status, &capture_id));
        if (status == hipStreamCaptureStatusNone)
            capture_id = 0;
        if (!layout_scratch.defined() || layout_stream != stream.id() ||
            layout_capture_id != capture_id || layout_scratch.numel() < size) {
            layout_scratch = at::zeros({size}, topk_idx.options());
            layout_stream = stream.id();
            layout_capture_id = capture_id;
        }
        scratch = layout_scratch.data_ptr<int64_t>();
    }
    layout::get_dispatch_layout(topk_idx.data_ptr<int64_t>(), per_rank.data_ptr<int>(),
                                nullptr,
                                per_expert.data_ptr<int>(), in_rank.data_ptr<bool>(), tokens,
                                static_cast<int>(topk_idx.size(1)), num_ranks, num_experts, stream, use_layout_opt, scratch);
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>, torch::Tensor, torch::Tensor,
           std::optional<EventHandle>>
Buffer::get_dispatch_layout(const torch::Tensor &topk_idx, int num_experts,
                            std::optional<EventHandle> &previous_event, bool async,
                            bool allocate_on_comm_stream, bool use_layout_opt) {
    EP_HOST_ASSERT(topk_idx.dim() == 2);
    EP_HOST_ASSERT(topk_idx.is_contiguous());
    EP_HOST_ASSERT(num_experts > 0);
    EP_HOST_ASSERT(num_experts % num_ranks == 0 && "num_experts must be divisible by num_ranks");

    // The legacy RDMA kernel also groups ranks in fixed blocks of eight. A
    // different IPC width can make its output larger than the allocated tensor.
    // Normal MNVL always uses a single RDMA rank with no RDMA count output.
    EP_HOST_ASSERT((normal_mnnvl || !low_latency_mode ||
                    layered_nvl_peers == std::min(num_ranks, NUM_MAX_NVL_PEERS)) &&
                   "get_dispatch_layout does not support variable IPC groups");
    const bool allow_histogram = use_layout_opt && is_intranode_layout();

    // A synchronous call has no work to overlap. Keep it on the caller's
    // stream, avoiding two event hand-offs. Explicit dependencies and async
    // calls retain the original communication-stream path below (without
    // scratch, so num_tokens > kHistogramThreads falls back to the legacy kernel).
    if (allow_histogram && !previous_event && !async && !allocate_on_comm_stream &&
        layout::use_histogram(num_ranks, num_experts)) {
        const auto opts = topk_idx.options().dtype(torch::kInt32);
        auto ranks = at::empty({num_ranks}, opts);
        auto experts = at::empty({num_experts}, opts);
        auto mask = at::empty({topk_idx.size(0), num_ranks}, opts.dtype(torch::kBool));
        get_dispatch_layout_out(topk_idx, num_experts, ranks, std::nullopt, experts, mask, use_layout_opt);
        return {ranks, std::nullopt, experts, mask, std::nullopt};
    }

    // Allocate all tensors on comm stream if set
    // NOTES: do not allocate tensors upfront!
    auto compute_stream = get_current_torch_stream();
    if (allocate_on_comm_stream) {
        EP_HOST_ASSERT(previous_event.has_value() and async);
        set_current_torch_stream(comm_stream);
    }

    // Wait previous tasks to be finished
    if (previous_event.has_value()) {
        stream_wait(comm_stream, previous_event.value());
    } else {
        stream_wait(comm_stream, compute_stream);
    }

    auto num_tokens = static_cast<int>(topk_idx.size(0)),
         num_topk   = static_cast<int>(topk_idx.size(1));
    auto num_tokens_per_rank =
        torch::empty({num_ranks}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    auto num_tokens_per_rdma_rank = std::optional<torch::Tensor>();
    auto num_tokens_per_expert    = torch::empty(
        {num_experts}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    auto is_token_in_rank = torch::empty(
        {num_tokens, num_ranks}, torch::TensorOptions().dtype(torch::kBool).device(torch::kCUDA));
    if (is_internode_available())
        num_tokens_per_rdma_rank = torch::empty(
            {num_rdma_ranks}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));

    layout::get_dispatch_layout(
        topk_idx.data_ptr<int64_t>(), num_tokens_per_rank.data_ptr<int>(),
        num_tokens_per_rdma_rank.has_value() ? num_tokens_per_rdma_rank.value().data_ptr<int>()
                                             : nullptr,
        num_tokens_per_expert.data_ptr<int>(), is_token_in_rank.data_ptr<bool>(), num_tokens,
        num_topk, num_ranks, num_experts, comm_stream, allow_histogram);

    // Wait streams
    std::optional<EventHandle> event;
    if (async) {
        event = EventHandle(comm_stream);
        for (auto &t : {topk_idx, num_tokens_per_rank, num_tokens_per_expert, is_token_in_rank}) {
            t.record_stream(comm_stream);
            if (allocate_on_comm_stream)
                t.record_stream(compute_stream);
        }
        for (auto &to : {num_tokens_per_rdma_rank}) {
            to.has_value() ? to->record_stream(comm_stream) : void();
            if (allocate_on_comm_stream)
                to.has_value() ? to->record_stream(compute_stream) : void();
        }
    } else {
        stream_wait(compute_stream, comm_stream);
    }

    // Switch back compute stream
    if (allocate_on_comm_stream)
        set_current_torch_stream(compute_stream);

    return {num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert, is_token_in_rank,
            event};
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<torch::Tensor>,
           std::optional<torch::Tensor>, std::vector<int>, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, std::optional<EventHandle>>
Buffer::intranode_dispatch(
    const torch::Tensor &x, const std::optional<torch::Tensor> &x_scales,
    const std::optional<torch::Tensor> &topk_idx, const std::optional<torch::Tensor> &topk_weights,
    const std::optional<torch::Tensor> &num_tokens_per_rank, const torch::Tensor &is_token_in_rank,
    const std::optional<torch::Tensor> &num_tokens_per_expert, int cached_num_recv_tokens,
    const std::optional<torch::Tensor> &cached_rank_prefix_matrix,
    const std::optional<torch::Tensor> &cached_channel_prefix_matrix, int expert_alignment,
    int num_worst_tokens, const Config &config, std::optional<EventHandle> &previous_event,
    bool async, bool allocate_on_comm_stream, const std::optional<torch::Tensor> &scatter_x,
    const std::optional<torch::Tensor> &scatter_x_scales,
    const std::optional<torch::Tensor> &scatter_output_index,
    const std::optional<torch::Tensor> &scatter_m_indices,
    const std::optional<torch::Tensor> &scatter_topk_weights,
    bool drop_on_overflow, const std::optional<torch::Tensor> &scatter_stats) {
    bool cached_mode = cached_rank_prefix_matrix.has_value();

    // One channel use two blocks, even-numbered blocks for sending, odd-numbered blocks for
    // receiving.
    EP_HOST_ASSERT(config.num_sms % 2 == 0);
    int num_channels = config.num_sms / 2;
    if (cached_mode) {
        EP_HOST_ASSERT(cached_rank_prefix_matrix.has_value());
        EP_HOST_ASSERT(cached_channel_prefix_matrix.has_value());
    } else {
        EP_HOST_ASSERT(num_tokens_per_rank.has_value());
        EP_HOST_ASSERT(num_tokens_per_expert.has_value());
    }

    // Type checks
    EP_HOST_ASSERT(is_token_in_rank.scalar_type() == torch::kBool);
    if (cached_mode) {
        EP_HOST_ASSERT(cached_rank_prefix_matrix->scalar_type() == torch::kInt32);
        EP_HOST_ASSERT(cached_channel_prefix_matrix->scalar_type() == torch::kInt32);
    } else {
        EP_HOST_ASSERT(num_tokens_per_expert->scalar_type() == torch::kInt32);
        EP_HOST_ASSERT(num_tokens_per_rank->scalar_type() == torch::kInt32);
    }

    // Shape and contiguous checks
    EP_HOST_ASSERT(x.dim() == 2 and x.is_contiguous());
    EP_HOST_ASSERT((x.size(1) * x.element_size()) % sizeof(int4) == 0);
    EP_HOST_ASSERT(is_token_in_rank.dim() == 2 and is_token_in_rank.is_contiguous());
    EP_HOST_ASSERT(is_token_in_rank.size(0) == x.size(0) and
                       is_token_in_rank.size(1) == num_ranks);
    if (cached_mode) {
        EP_HOST_ASSERT(cached_rank_prefix_matrix->dim() == 2 and
                           cached_rank_prefix_matrix->is_contiguous());
        EP_HOST_ASSERT(cached_rank_prefix_matrix->size(0) == num_ranks and
                           cached_rank_prefix_matrix->size(1) == num_ranks);
        EP_HOST_ASSERT(cached_channel_prefix_matrix->dim() == 2 and
                           cached_channel_prefix_matrix->is_contiguous());
        EP_HOST_ASSERT(cached_channel_prefix_matrix->size(0) == num_ranks and
                           cached_channel_prefix_matrix->size(1) == num_channels);
    } else {
        EP_HOST_ASSERT(num_tokens_per_expert->dim() == 1 and
                           num_tokens_per_expert->is_contiguous());
        EP_HOST_ASSERT(num_tokens_per_expert->size(0) % num_ranks == 0);
        EP_HOST_ASSERT(num_tokens_per_expert->size(0) / num_ranks <= NUM_MAX_LOCAL_EXPERTS);
        EP_HOST_ASSERT(num_tokens_per_rank->dim() == 1 and
                           num_tokens_per_rank->is_contiguous());
        EP_HOST_ASSERT(num_tokens_per_rank->size(0) == num_ranks);
    }

    auto num_tokens = static_cast<int>(x.size(0)), hidden = static_cast<int>(x.size(1));
    auto num_experts       = cached_mode ? 0 : static_cast<int>(num_tokens_per_expert->size(0)),
         num_local_experts = num_experts / num_ranks;

    // Top-k checks
    int      num_topk         = 0;
    int64_t *topk_idx_ptr     = nullptr;
    float   *topk_weights_ptr = nullptr;
    EP_HOST_ASSERT(topk_idx.has_value() == topk_weights.has_value());
    if (topk_idx.has_value()) {
        num_topk = static_cast<int>(topk_idx->size(1));
        EP_HOST_ASSERT(num_experts > 0);
        EP_HOST_ASSERT(topk_idx->dim() == 2 and topk_idx->is_contiguous());
        EP_HOST_ASSERT(topk_weights->dim() == 2 and topk_weights->is_contiguous());
        EP_HOST_ASSERT(num_tokens == topk_idx->size(0) and num_tokens == topk_weights->size(0));
        EP_HOST_ASSERT(num_topk == topk_weights->size(1));
        EP_HOST_ASSERT(topk_weights->scalar_type() == torch::kFloat32);
        topk_idx_ptr     = topk_idx->data_ptr<int64_t>();
        topk_weights_ptr = topk_weights->data_ptr<float>();
        // An empty batch has no routes. `data_ptr()` on a zero-element tensor is not reliably
        // null, while the kernels assert the paired pointers agree, so pin both.
        if (num_tokens == 0)
            topk_idx_ptr = nullptr, topk_weights_ptr = nullptr;
    }

    // FP8 scales checks
    float *x_scales_ptr = nullptr;
    int    num_scales = 0, scale_token_stride = 0, scale_hidden_stride = 0;
    if (x_scales.has_value()) {
        EP_HOST_ASSERT(x.element_size() == 1);
        EP_HOST_ASSERT(x_scales->scalar_type() == torch::kFloat32 or
                           x_scales->scalar_type() == torch::kInt);
        EP_HOST_ASSERT(x_scales->dim() == 2);
        EP_HOST_ASSERT(x_scales->size(0) == num_tokens);
        num_scales          = x_scales->dim() == 1 ? 1 : static_cast<int>(x_scales->size(1));
        x_scales_ptr        = static_cast<float *>(x_scales->data_ptr());
        scale_token_stride  = static_cast<int>(x_scales->stride(0));
        scale_hidden_stride = static_cast<int>(x_scales->stride(1));
    }

    // Match the launcher's subgroup width: MNVL EP16 and below use full warps,
    // while larger MNVL groups use the emulated-warp specialization.
    const bool super_node_kernels = normal_mnnvl and num_ranks > 16;
    // A scatter row resolves one route per lane inside that subgroup, so the routing width is
    // capped by the same group the kernel runs with: 64 lanes up to EP16, 32 at EP32, 16 at EP40.
    const int scatter_group =
        super_node_kernels ? (num_ranks == 40 ? 16 : kEmulatedWarpSize) : kWarpSize;

    // Validate the fused-scatter destination before the stream switch below: a throw from these
    // must not leave the caller's current stream on our comm stream.
    int scatter_topk = 0;
    // `drop_on_overflow` only has meaning together with a scatter destination; without one the
    // capacity below would be read from an empty optional.
    EP_HOST_ASSERT(not drop_on_overflow or scatter_x.has_value());
    if (scatter_x.has_value()) {
        EP_HOST_ASSERT(scatter_output_index.has_value());
        EP_HOST_ASSERT(scatter_output_index->scalar_type() == torch::kInt32);
        EP_HOST_ASSERT(scatter_output_index->dim() == 2 and scatter_output_index->is_contiguous());
        scatter_topk = static_cast<int>(scatter_output_index->size(1));
        EP_HOST_ASSERT(scatter_topk <= scatter_group);

        if (cached_mode) {
            // Cached scatter replay: validate the index and buffers match the forward layout.
            EP_HOST_ASSERT(scatter_m_indices.has_value() == false);
            EP_HOST_ASSERT(scatter_output_index->size(0) >= cached_num_recv_tokens);
            // The replay derives the row stride from this index's own width, so an empty table
            // would index one row per token regardless of the forward layout. Forward is pinned
            // to `num_topk` above; replay has no top-k argument to compare against.
            EP_HOST_ASSERT(scatter_topk > 0);
        } else {
            // Forward scatter: needs notify_dispatch's counts. With num_worst_tokens the outputs
            // are checked here before any traffic; without it they are sized after the CPU sync below.
            // The route-per-lane resolution caps top-k at the subgroup width (checked above),
            // not the rank count: EP40 runs 16-lane groups, EP32 32-lane ones.
            EP_HOST_ASSERT(num_ranks <= NUM_MAX_MNNVL_PEERS);
            // notify_dispatch seeds the counters out of a fixed-size shared array, so reject the
            // oversized case here instead of trapping the device mid-run.
            EP_HOST_ASSERT(num_local_experts <= NUM_MAX_LOCAL_EXPERTS_FOR_SCATTER);
            EP_HOST_ASSERT(topk_idx.has_value());
            EP_HOST_ASSERT(scatter_topk == num_topk);
            EP_HOST_ASSERT(num_worst_tokens == 0 or
                           scatter_output_index->size(0) >= num_worst_tokens);
        }
        EP_HOST_ASSERT(scatter_x->dim() == 2 and scatter_x->is_contiguous());
        EP_HOST_ASSERT(scatter_x->size(1) == hidden);
        EP_HOST_ASSERT(scatter_x->element_size() == x.element_size());
        // Every destination is handed to the kernel as a raw pointer, so a tensor on another GPU
        // (or on the host) would be dereferenced by the wrong device. Check all of them here.
        EP_HOST_ASSERT(scatter_x->device() == x.device());
        EP_HOST_ASSERT(scatter_output_index->device() == x.device());
        if (scatter_x_scales.has_value())
            EP_HOST_ASSERT(scatter_x_scales->device() == x.device());
        if (scatter_m_indices.has_value())
            EP_HOST_ASSERT(scatter_m_indices->device() == x.device());
        if (scatter_topk_weights.has_value())
            EP_HOST_ASSERT(scatter_topk_weights->device() == x.device());
        if (scatter_stats.has_value())
            EP_HOST_ASSERT(scatter_stats->device() == x.device());
        if (drop_on_overflow and not cached_mode) {
            // The capacity is the caller's buffer and must stay fixed across replays. In cached
            // mode the flag is a no-op: the replay follows the forward index, which already
            // carries -1 for every dropped route and is skipped.
            // The route-per-lane resolution caps top-k at the subgroup width (checked above),
            // not the rank count: EP40 runs 16-lane groups, EP32 32-lane ones.
            EP_HOST_ASSERT(num_ranks <= NUM_MAX_MNNVL_PEERS);
            EP_HOST_ASSERT(num_local_experts <= NUM_MAX_LOCAL_EXPERTS_FOR_SCATTER);
            EP_HOST_ASSERT(scatter_x->size(0) > 0);
            if (scatter_stats.has_value()) {
                EP_HOST_ASSERT(scatter_stats->scalar_type() == torch::kInt32);
                EP_HOST_ASSERT(scatter_stats->dim() == 2 and scatter_stats->is_contiguous());
                EP_HOST_ASSERT(scatter_stats->size(0) == 4);
                // The kernel strides rows by the local expert count, so a wider table would
                // shift every row after the first.
                EP_HOST_ASSERT(scatter_stats->size(1) == num_local_experts);
            }
        }
        // Each expert's rows are aligned up to `expert_alignment`, so the worst-token bound
        // needs slack for the padding or the kernel writes past the caller's buffer.
        if (not cached_mode and num_worst_tokens > 0 and not drop_on_overflow) {
            EP_HOST_ASSERT(scatter_x->size(0) >= num_worst_tokens +
                               static_cast<int64_t>(num_local_experts) * (expert_alignment - 1));
        }
        if (num_scales > 0) {
            EP_HOST_ASSERT(scatter_x_scales.has_value());
            // The scatter writes float bits through a float pointer, so unlike `x_scales` (which
            // also accepts kInt) this destination has to be kFloat32.
            EP_HOST_ASSERT(scatter_x_scales->scalar_type() == torch::kFloat32);
            EP_HOST_ASSERT(x_scales->scalar_type() == torch::kFloat32);
            EP_HOST_ASSERT(scatter_x_scales->dim() == 2 and scatter_x_scales->is_contiguous());
            EP_HOST_ASSERT(scatter_x_scales->size(1) == num_scales);
            // A replay writes the rows its cached index names, so the scales buffer has to cover
            // the same rows as the payload in both modes, not only the sized-from-counts path.
            if (cached_mode or num_worst_tokens > 0 or drop_on_overflow) {
                EP_HOST_ASSERT(scatter_x_scales->size(0) >= scatter_x->size(0));
            }
        }
        if (scatter_m_indices.has_value()) {
            EP_HOST_ASSERT(not cached_mode);
            EP_HOST_ASSERT(scatter_m_indices->is_cuda() and scatter_m_indices->is_contiguous());
            EP_HOST_ASSERT(scatter_m_indices->dim() == 1);
            EP_HOST_ASSERT(scatter_m_indices->scalar_type() == torch::kInt32);
            // Exact-count dispatch grows this table from the notified counts below;
            // a reused payload buffer may retain more rows than this call needs. A fixed
            // capacity never grows, so it has to cover every row up front.
            EP_HOST_ASSERT(not (drop_on_overflow or num_worst_tokens > 0) or
                           scatter_m_indices->numel() >= scatter_x->size(0));
        }
        if (scatter_topk_weights.has_value()) {
            // The sender stages top-k weights only on the forward path, so a replay has nothing
            // to place and the flag is rejected rather than silently ignored.
            EP_HOST_ASSERT(not cached_mode);
            EP_HOST_ASSERT(scatter_topk_weights->is_cuda() and
                           scatter_topk_weights->is_contiguous());
            EP_HOST_ASSERT(scatter_topk_weights->dim() == 1);
            EP_HOST_ASSERT(scatter_topk_weights->scalar_type() == torch::kFloat32);
            // One value per expert-major row. With a fixed capacity nothing grows, so the caller's
            // buffer has to cover every row the kernel can reach; otherwise the host grows it below.
            EP_HOST_ASSERT(not (drop_on_overflow or num_worst_tokens > 0) or
                           scatter_topk_weights->numel() >= scatter_x->size(0));
        }
    }

    // Allocate all tensors on comm stream if set
    // NOTES: do not allocate tensors upfront!
    auto compute_stream = get_current_torch_stream();
    if (allocate_on_comm_stream) {
        EP_HOST_ASSERT(previous_event.has_value() and async);
        set_current_torch_stream(comm_stream);
    }

    // Wait previous tasks to be finished
    if (previous_event.has_value()) {
        stream_wait(comm_stream, previous_event.value());
    } else {
        stream_wait(comm_stream, compute_stream);
    }

    // Set up the expert-major destination; notify_dispatch seeds `scatter_counters` with each
    // local expert's first row.
    void         *scatter_x_ptr            = nullptr;
    int           scatter_rows             = 0;
    float        *scatter_x_scales_ptr     = nullptr;
    int          *scatter_output_index_ptr = nullptr;
    int          *scatter_m_indices_ptr    = nullptr;
    int          *scatter_counters_ptr     = nullptr;
    int          *scatter_limits_ptr       = nullptr;
    int          *scatter_stats_ptr        = nullptr;
    float        *scatter_topk_weights_ptr = nullptr;
    // Full table length, so notify_dispatch defines every row, not just filled ones.
    int           scatter_m_indices_len    = 0;
    torch::Tensor scatter_counters, scatter_limits;
    if (scatter_x.has_value() and not cached_mode) {
        if (scatter_m_indices.has_value() and num_worst_tokens > 0) {
            scatter_m_indices_ptr = scatter_m_indices->data_ptr<int>();
            scatter_m_indices_len = static_cast<int>(scatter_m_indices->numel());
        }
        auto i32_opts = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
        // NOT torch::zeros: that memset would land on the compute stream, which the comm
        // stream no longer waits for; notify_dispatch seeds it on the comm stream.
        scatter_counters     = torch::empty({num_local_experts}, i32_opts);
        scatter_counters_ptr = scatter_counters.data_ptr<int>();
        if (drop_on_overflow) {
            // Exclusive per-expert row limit; notify_dispatch fills it from the fixed capacity.
            scatter_limits     = torch::empty({num_local_experts}, i32_opts);
            scatter_limits_ptr = scatter_limits.data_ptr<int>();
        }
        if (scatter_stats.has_value()) {
            scatter_stats_ptr = scatter_stats->data_ptr<int>();
        }
    }

    // Create handles (only return for non-cached mode)
    int              num_recv_tokens       = -1;
    auto             rank_prefix_matrix    = torch::Tensor();
    auto             channel_prefix_matrix = torch::Tensor();
    std::vector<int> num_recv_tokens_per_expert_list;
    torch::Tensor    num_recv_tokens_per_expert = torch::empty(
        {num_local_experts}, torch::TensorOptions().dtype(torch::kLong).device(torch::kCUDA));

    // Barrier or send sizes
    // To clean: channel start/end offset, head and tail
    int num_memset_int = num_channels * num_ranks * 4;
    if (cached_mode) {
        num_recv_tokens       = cached_num_recv_tokens;
        rank_prefix_matrix    = cached_rank_prefix_matrix.value();
        channel_prefix_matrix = cached_channel_prefix_matrix.value();

        // Copy rank prefix matrix and clean flags
        intranode::cached_notify_dispatch(
            rank_prefix_matrix.data_ptr<int>(), num_memset_int, buffer_ptrs_gpu,
            barrier_signal_ptrs_gpu, rank, num_ranks, comm_stream);
    } else {
        rank_prefix_matrix =
            torch::empty({num_ranks, num_ranks},
                         torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
        channel_prefix_matrix =
            torch::empty({num_ranks, num_channels},
                         torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));

        // Send sizes
        // Meta information:
        //  - Size prefix by ranks, shaped as `[num_ranks, num_ranks]`
        //  - Size prefix by experts (not used later), shaped as `[num_ranks, num_local_experts]`
        // NOTES: no more token dropping in this version
        *moe_recv_counter = -1;
        for (int i = 0; i < num_local_experts; ++i)
            moe_recv_expert_counter[i] = -1;
        EP_HOST_ASSERT(num_ranks * (num_ranks + num_local_experts) * sizeof(int) <=
                           num_nvl_bytes);
        intranode::notify_dispatch(
            num_tokens_per_rank->data_ptr<int>(), moe_recv_counter_mapped, num_ranks,
            num_tokens_per_expert->data_ptr<int>(), moe_recv_expert_counter_mapped,
            num_recv_tokens_per_expert.data_ptr<int64_t>(), num_experts, num_tokens,
            is_token_in_rank.data_ptr<bool>(), channel_prefix_matrix.data_ptr<int>(),
            rank_prefix_matrix.data_ptr<int>(), num_memset_int, expert_alignment, buffer_ptrs_gpu,
            barrier_signal_ptrs_gpu, rank, comm_stream, num_channels, scatter_counters_ptr,
            scatter_limits_ptr, scatter_stats_ptr,
            drop_on_overflow ? static_cast<int>(scatter_x->size(0)) : 0,
            scatter_m_indices_ptr, scatter_m_indices_len);

        if (num_worst_tokens > 0) {
            // No CPU sync, just allocate the worst case
            num_recv_tokens = num_worst_tokens;

            // Must be forward with top-k stuffs
            EP_HOST_ASSERT(topk_idx.has_value());
            EP_HOST_ASSERT(topk_weights.has_value());
        } else {
            // Synchronize total received tokens and tokens per expert
            auto start_time = std::chrono::high_resolution_clock::now();
            while (true) {
                // Read total count
                num_recv_tokens = static_cast<int>(*moe_recv_counter);

                // Read per-expert count
                bool ready = (num_recv_tokens >= 0);
                for (int i = 0; i < num_local_experts and ready; ++i)
                    ready &= moe_recv_expert_counter[i] >= 0;

                if (ready)
                    break;

                // Timeout check
                if (std::chrono::duration_cast<std::chrono::seconds>(
                        std::chrono::high_resolution_clock::now() - start_time)
                        .count() > get_num_cpu_timeout_secs())
                    throw std::runtime_error("DeepEP error: CPU recv timeout");
            }
            num_recv_tokens_per_expert_list = std::vector<int>(
                moe_recv_expert_counter, moe_recv_expert_counter + num_local_experts);
        }
    }

    if (scatter_x.has_value()) {
        if (num_worst_tokens == 0 and not cached_mode) {
            // Grow only, so a caller may reuse one buffer across steps; rows = sum of the aligned
            // per-expert counts. On the compute stream: per-stream pools strand 3.3 GB otherwise.
            if (allocate_on_comm_stream)
                set_current_torch_stream(compute_stream);
            int64_t     rows      = 0;
            const void *was_x     = scatter_x->data_ptr();
            const void *was_scale = num_scales > 0 ? scatter_x_scales->data_ptr() : nullptr;
            const void *was_index = scatter_output_index->data_ptr();
            const void *was_m_indices = scatter_m_indices.has_value()
                                            ? scatter_m_indices->data_ptr() : nullptr;
            const void *was_weights = scatter_topk_weights.has_value()
                                          ? scatter_topk_weights->data_ptr() : nullptr;
            for (const int count : num_recv_tokens_per_expert_list)
                rows += count;
            // drop_on_overflow keeps the caller's capacity: notify_dispatch already capped each
            // expert's block to what fits, so `rows` may exceed it and must not resize.
            if (not drop_on_overflow) {
                if (scatter_x->size(0) < rows)
                    scatter_x->resize_({rows, hidden});
                if (num_scales > 0 and scatter_x_scales->size(0) < rows)
                    scatter_x_scales->resize_({rows, num_scales});
                if (scatter_m_indices.has_value() and scatter_m_indices->numel() < rows)
                    scatter_m_indices->resize_({rows});
                // Grow to the same length the zero-fill below covers: a reused payload buffer can
                // be larger than this call's rows, and the fill goes to the payload's length.
                const int64_t weight_rows_needed = scatter_x->size(0);
                if (scatter_topk_weights.has_value() and
                    scatter_topk_weights->numel() < weight_rows_needed)
                    scatter_topk_weights->resize_({weight_rows_needed});
                scatter_output_index->resize_({num_recv_tokens, scatter_topk});
            } else if (scatter_output_index->size(0) < num_recv_tokens) {
                // The index is part of the caller's fixed graph state; only the row bound may grow.
                scatter_output_index->resize_({num_recv_tokens, scatter_topk});
            }
            const bool fresh = (scatter_m_indices.has_value() and
                                scatter_m_indices->data_ptr() != was_m_indices) or
                               (scatter_topk_weights.has_value() and
                                scatter_topk_weights->data_ptr() != was_weights) or
                               scatter_x->data_ptr() != was_x or
                               scatter_output_index->data_ptr() != was_index or
                               (num_scales > 0 and scatter_x_scales->data_ptr() != was_scale);
            if (allocate_on_comm_stream)
                set_current_torch_stream(comm_stream);
            // resize_ may enqueue a preserving copy on the compute stream after
            // dispatch's initial stream dependency. Fence that copy before the
            // receive kernel writes the new storage, regardless of allocation mode.
            if (fresh)
                stream_wait(comm_stream, compute_stream);
        }
        if (num_worst_tokens == 0 and not cached_mode and scatter_m_indices.has_value()) {
            // The notification already returned the exact padded counts. Initialize
            // the newly sized table on the same comm stream before receive scatter.
            scatter_m_indices_ptr = scatter_m_indices->data_ptr<int>();
            if (scatter_m_indices->numel() > 0)
                CUDA_CHECK(hipMemsetAsync(scatter_m_indices_ptr, 0xff,
                                         scatter_m_indices->numel() * sizeof(int), comm_stream));
        }
        scatter_x_ptr            = scatter_x->data_ptr();
        scatter_rows             = static_cast<int>(scatter_x->size(0));
        scatter_output_index_ptr = scatter_output_index->data_ptr<int>();
        if (num_scales > 0)
            scatter_x_scales_ptr = static_cast<float *>(scatter_x_scales->data_ptr());
        if (scatter_topk_weights.has_value()) {
            // Padding rows must read as zero, not as whatever the buffer held; the scatter then
            // overwrites the rows routes actually occupy. Fixed capacity means a full-length fill.
            scatter_topk_weights_ptr = scatter_topk_weights->data_ptr<float>();
            const int64_t cleared = drop_on_overflow
                                        ? static_cast<int64_t>(scatter_topk_weights->numel())
                                        : static_cast<int64_t>(scatter_x->size(0));
            if (cleared > 0)
                CUDA_CHECK(hipMemsetAsync(scatter_topk_weights_ptr, 0,
                                          cleared * sizeof(float), comm_stream));
        }
    }

    // Allocate new tensors
    auto recv_x       = torch::empty({num_recv_tokens, hidden}, x.options());
    auto recv_src_idx = torch::empty(
        {num_recv_tokens}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    auto recv_topk_idx     = std::optional<torch::Tensor>(),
         recv_topk_weights = std::optional<torch::Tensor>(),
         recv_x_scales     = std::optional<torch::Tensor>();
    auto recv_channel_prefix_matrix =
        torch::empty({num_ranks, num_channels},
                     torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    auto send_head = torch::empty({num_tokens, num_ranks},
                                  torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));

    // Assign pointers
    int64_t *recv_topk_idx_ptr     = nullptr;
    float   *recv_topk_weights_ptr = nullptr;
    float   *recv_x_scales_ptr     = nullptr;
    if (topk_idx.has_value()) {
        recv_topk_idx         = torch::empty({num_recv_tokens, num_topk}, topk_idx->options());
        recv_topk_weights     = torch::empty({num_recv_tokens, num_topk}, topk_weights->options());
        recv_topk_idx_ptr     = recv_topk_idx->data_ptr<int64_t>();
        recv_topk_weights_ptr = recv_topk_weights->data_ptr<float>();
    }
    if (x_scales.has_value()) {
        recv_x_scales     = x_scales->dim() == 1
                                ? torch::empty({num_recv_tokens}, x_scales->options())
                                : torch::empty({num_recv_tokens, num_scales}, x_scales->options());
        recv_x_scales_ptr = static_cast<float *>(recv_x_scales->data_ptr());
    }

    // Dispatch
    // Compute in 64-bit: `num_channels * num_ranks * num_max_nvl_chunked_recv_tokens * hidden`
    // alone can exceed INT32_MAX at EP>=64 (cf. the matching int64 path in the dispatch kernel),
    // and an overflowed negative term would silently satisfy `<= num_nvl_bytes`.
    const int64_t nch = num_channels, nr = num_ranks, nrt = config.num_max_nvl_chunked_recv_tokens;
    EP_HOST_ASSERT(static_cast<int64_t>(nr) * nr * sizeof(int) +            // Size prefix matrix
                           nch * nr * sizeof(int) +     // Channel start offset
                           nch * nr * sizeof(int) +     // Channel end offset
                           nch * nr * sizeof(int) * 2 + // Queue head and tail
                           nch * nr * nrt * hidden * recv_x.element_size() + // Data buffer
                           nch * nr * nrt * sizeof(int) + // Source index buffer
                           nch * nr * nrt * num_topk * sizeof(int64_t) + // Top-k index buffer
                           nch * nr * nrt * num_topk * sizeof(float) + // Top-k weight buffer
                           nch * nr * nrt * sizeof(float) * num_scales // FP8 scale buffer
                       <= static_cast<int64_t>(num_nvl_bytes));
    // EP16 and below fit the full 64-lane-warp intranode kernels (1024 threads = one warp per rank)
    // EP32 uses 32-lane groups; EP40 uses 16-lane groups to fit one block.
    auto dispatch_launcher =
        super_node_kernels ? intranode::dispatch_super_node : intranode::dispatch;
    dispatch_launcher(
        recv_x.data_ptr(), recv_x_scales_ptr, recv_src_idx.data_ptr<int>(), recv_topk_idx_ptr,
        recv_topk_weights_ptr, recv_channel_prefix_matrix.data_ptr<int>(), send_head.data_ptr<int>(),
        x.data_ptr(), x_scales_ptr, topk_idx_ptr, topk_weights_ptr,
        is_token_in_rank.data_ptr<bool>(), channel_prefix_matrix.data_ptr<int>(), num_tokens,
        num_worst_tokens, static_cast<int>(hidden * recv_x.element_size() / sizeof(int4)), num_topk,
        num_experts, num_scales, scale_token_stride, scale_hidden_stride, buffer_ptrs_gpu, rank,
        num_ranks, comm_stream, config.num_sms, config.num_max_nvl_chunked_send_tokens,
        config.num_max_nvl_chunked_recv_tokens, scatter_x_ptr, scatter_rows, scatter_x_scales_ptr,
        scatter_topk_weights_ptr, scatter_output_index_ptr, scatter_m_indices_ptr,
        scatter_counters_ptr, scatter_limits_ptr, scatter_topk);

    // Allocated here but consumed on the comm stream; record before it goes out of scope.
    if (scatter_x.has_value() and not cached_mode) {
        scatter_counters.record_stream(comm_stream);
        if (drop_on_overflow)
            scatter_limits.record_stream(comm_stream);
    }

    // Wait streams
    std::optional<EventHandle> event;
    if (async) {
        event = EventHandle(comm_stream);
        for (auto &t : {x, is_token_in_rank, rank_prefix_matrix, channel_prefix_matrix, recv_x,
                        recv_src_idx, recv_channel_prefix_matrix, send_head}) {
            t.record_stream(comm_stream);
            if (allocate_on_comm_stream)
                t.record_stream(compute_stream);
        }
        for (auto &to :
             {x_scales, topk_idx, topk_weights, num_tokens_per_rank, num_tokens_per_expert,
              cached_channel_prefix_matrix, cached_rank_prefix_matrix, recv_topk_idx,
              recv_topk_weights, recv_x_scales, scatter_x, scatter_x_scales, scatter_output_index,
              scatter_m_indices, scatter_stats, scatter_topk_weights}) {
            to.has_value() ? to->record_stream(comm_stream) : void();
            if (allocate_on_comm_stream)
                to.has_value() ? to->record_stream(compute_stream) : void();
        }
    } else {
        stream_wait(compute_stream, comm_stream);
    }

    // Switch back compute stream
    if (allocate_on_comm_stream)
        set_current_torch_stream(compute_stream);

    // Return values
    return {recv_x,
            recv_x_scales,
            recv_topk_idx,
            recv_topk_weights,
            num_recv_tokens_per_expert_list,
            num_recv_tokens_per_expert,
            rank_prefix_matrix,
            channel_prefix_matrix,
            recv_channel_prefix_matrix,
            recv_src_idx,
            send_head,
            event};
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<EventHandle>>
Buffer::intranode_combine(const torch::Tensor &x, const std::optional<torch::Tensor> &topk_weights,
                          const std::optional<torch::Tensor> &bias_0,
                          const std::optional<torch::Tensor> &bias_1, const torch::Tensor &src_idx,
                          const torch::Tensor &rank_prefix_matrix,
                          const torch::Tensor &channel_prefix_matrix,
                          const torch::Tensor &send_head, const Config &config,
                          std::optional<EventHandle> &previous_event, bool async,
                          bool allocate_on_comm_stream,
                          const std::optional<torch::Tensor> &gather_index,
                          const std::optional<torch::Tensor> &gather_topk_ids,
                          const std::optional<torch::Tensor> &gather_weights,
                          const std::optional<torch::Tensor> &out,
                          const std::optional<torch::Tensor> &out_topk_weights) {
    EP_HOST_ASSERT(x.dim() == 2 and x.is_contiguous());
    EP_HOST_ASSERT(src_idx.dim() == 1 and src_idx.is_contiguous() and
                       src_idx.scalar_type() == torch::kInt32);
    EP_HOST_ASSERT(send_head.dim() == 2 and send_head.is_contiguous() and
                       send_head.scalar_type() == torch::kInt32);
    EP_HOST_ASSERT(rank_prefix_matrix.dim() == 2 and rank_prefix_matrix.is_contiguous() and
                       rank_prefix_matrix.scalar_type() == torch::kInt32);
    EP_HOST_ASSERT(channel_prefix_matrix.dim() == 2 and
                       channel_prefix_matrix.is_contiguous() and
                       channel_prefix_matrix.scalar_type() == torch::kInt32);

    // One channel use two blocks, even-numbered blocks for sending, odd-numbered blocks for
    // receiving.
    EP_HOST_ASSERT(config.num_sms % 2 == 0);
    int num_channels = config.num_sms / 2;

    // With a gather index, `x` is the padded expanded buffer; the token count is the index's rows.
    auto hidden     = static_cast<int>(x.size(1));
    auto num_tokens = gather_index.has_value() ? static_cast<int>(gather_index->size(0))
                                               : static_cast<int>(x.size(0));
    if (gather_index.has_value()) {
        EP_HOST_ASSERT(gather_topk_ids.has_value() and gather_weights.has_value());
        EP_HOST_ASSERT(gather_index->dim() == 2 and gather_index->is_contiguous() and
                       gather_index->scalar_type() == torch::kInt32);
        // The lane-shuffle broadcast wraps at kWarpSize, so a wider topk reads the wrong row.
        EP_HOST_ASSERT(gather_index->size(1) <= kWarpSize);
        EP_HOST_ASSERT(gather_topk_ids->sizes() == gather_index->sizes() and
                       gather_topk_ids->is_contiguous() and
                       gather_topk_ids->scalar_type() == torch::kInt64);
        EP_HOST_ASSERT(gather_weights->sizes() == gather_index->sizes() and
                       gather_weights->is_contiguous() and
                       gather_weights->scalar_type() == torch::kFloat32);
    }
    auto num_recv_tokens = static_cast<int>(send_head.size(0));
    EP_HOST_ASSERT(src_idx.size(0) == num_tokens);
    EP_HOST_ASSERT(send_head.size(1) == num_ranks);
    EP_HOST_ASSERT(rank_prefix_matrix.size(0) == num_ranks and
                       rank_prefix_matrix.size(1) == num_ranks);
    EP_HOST_ASSERT(channel_prefix_matrix.size(0) == num_ranks and
                       channel_prefix_matrix.size(1) == num_channels);
    EP_HOST_ASSERT((hidden * x.element_size()) % sizeof(int4) == 0);

    // A gather index means the caller skipped its ep_gather and passes the expanded `x`; all
    // preconditions are asserted here, before the stream switch rewrites the current stream.
    int gather_topk = 0;
    int num_topk = 0;
    if (gather_index.has_value()) {
        gather_topk = static_cast<int>(gather_index->size(1));
    }
    // Validate topk_weights for gradient passthrough.
    const float *topk_weights_ptr = nullptr;
    float *recv_topk_weights_ptr = nullptr;
    if (topk_weights.has_value()) {
        EP_HOST_ASSERT(topk_weights->is_contiguous() and
                       topk_weights->scalar_type() == torch::kFloat32);
        if (gather_index.has_value()) {
            // The gather path threads the gradient straight through the scatter buffer: one
            // value per `x` row, picked up via `gather_index` exactly like `x` itself, in the
            // same row order `dispatch_scatter`'s `scatter_topk_weights` writes on the way in.
            EP_HOST_ASSERT(topk_weights->dim() == 1 and topk_weights->size(0) == x.size(0));
            num_topk = gather_topk;
        } else {
            // Gradients arrive in sending-row order; the reduction returns them in
            // original-token order.
            EP_HOST_ASSERT(topk_weights->dim() == 2 and topk_weights->size(0) == num_tokens);
            num_topk = static_cast<int>(topk_weights->size(1));
        }
        // Both the send and the reduce write this width with one lane per column inside a single
        // subgroup wave; columns past the group width would be silently left unwritten.
        EP_HOST_ASSERT(num_topk <= kWarpSize);
        topk_weights_ptr = topk_weights->data_ptr<float>();
    }
    const int64_t row_bytes = static_cast<int64_t>(hidden) * x.element_size();
    // Only the gather path carries top-k weight gradients through the peer slots, so only it
    // pays for the extra region; the default combine keeps its upstream slot capacity.
    const int64_t weight_bytes =
        gather_index.has_value() ? static_cast<int64_t>(num_topk) * sizeof(float) : 0;
    const int64_t slot_bytes = row_bytes + weight_bytes;
    const int64_t num_slots =
        slot_bytes > 0 ? static_cast<int64_t>(num_nvl_bytes) / (num_ranks * slot_bytes) : 0;
    if (gather_index.has_value()) {
        // MNNVL peers share one address space exactly like same-host ones, so the direct peer
        // stores plus the single barrier the gather needs are valid there too; only the rank
        // set is bounded, and the launcher's switch enumerates it.
        EP_HOST_ASSERT(num_ranks <= NUM_MAX_MNNVL_PEERS);
        // The gather path is where a caller can request both in-place outputs, since it owns
        // the value channels as well. Validated here, before the stream switch, so a bad
        // argument cannot leave a peer waiting on a launch that never completes.
        if (out.has_value()) {
            EP_HOST_ASSERT(out->dim() == 2 and out->is_contiguous());
            EP_HOST_ASSERT(out->size(0) == num_recv_tokens and out->size(1) == hidden);
            EP_HOST_ASSERT(out->scalar_type() == x.scalar_type());
            EP_HOST_ASSERT(out->device() == x.device());
        }
        if (out_topk_weights.has_value()) {
            EP_HOST_ASSERT(topk_weights.has_value());
            EP_HOST_ASSERT(out_topk_weights->dim() == 2 and
                           out_topk_weights->is_contiguous() and
                           out_topk_weights->scalar_type() == torch::kFloat32);
            EP_HOST_ASSERT(out_topk_weights->size(0) == num_recv_tokens and
                           out_topk_weights->size(1) == num_topk);
            EP_HOST_ASSERT(out_topk_weights->device() == x.device());
        }
        // One slot per (source rank, recv token), so the capacity comes from the buffer size and
        // not from the chunked ring. Say so with the numbers: the remedy is a config change.
        if (num_slots < num_recv_tokens)
            throw EPException("combine_gather", __FILE__, __LINE__,
                              "NVL slot capacity " + std::to_string(num_slots) +
                                  " < received tokens " + std::to_string(num_recv_tokens) +
                                  "; enlarge the NVL buffer (" + std::to_string(num_nvl_bytes) +
                                  " bytes), raise num_sms or num_max_nvl_chunked_recv_tokens in "
                                  "the DeepEP config, or turn the gather fusion off (sibling "
                                  "ranks already in the combine will report a barrier "
                                  "timeout: same root cause)");
    }

    // Allocate all tensors on comm stream if set
    // NOTES: do not allocate tensors upfront!
    auto compute_stream = get_current_torch_stream();
    if (allocate_on_comm_stream) {
        EP_HOST_ASSERT(previous_event.has_value() and async);
        set_current_torch_stream(comm_stream);
    }

    // Wait previous tasks to be finished
    if (previous_event.has_value()) {
        stream_wait(comm_stream, previous_event.value());
    } else {
        stream_wait(comm_stream, compute_stream);
    }

    // Allocate recv_topk_weights if needed.
    std::optional<torch::Tensor> recv_topk_weights;
    if (topk_weights.has_value()) {
        if (out_topk_weights.has_value()) {
            recv_topk_weights = out_topk_weights.value();
        } else {
            recv_topk_weights = torch::empty({num_recv_tokens, num_topk}, topk_weights->options());
        }
        recv_topk_weights_ptr = recv_topk_weights->data_ptr<float>();
    } else {
        EP_HOST_ASSERT(not out_topk_weights.has_value());
    }

    // Launch barrier and reset queue head and tail
    EP_HOST_ASSERT(num_channels * num_ranks * sizeof(int) * 2 <= num_nvl_bytes);
    const bool super_node_kernels = normal_mnnvl and num_ranks > 16;
    auto cached_notify_combine_launcher = super_node_kernels
                                              ? intranode::cached_notify_combine_super_node
                                              : intranode::cached_notify_combine;
    cached_notify_combine_launcher(
        buffer_ptrs_gpu, send_head.data_ptr<int>(), num_channels, num_recv_tokens,
        num_channels * num_ranks * 2, barrier_signal_ptrs_gpu, rank, num_ranks, comm_stream);

    // Assign bias pointers
    auto  bias_opts    = std::vector<std::optional<torch::Tensor>>({bias_0, bias_1});
    void *bias_ptrs[2] = {nullptr, nullptr};
    for (int i = 0; i < 2; ++i)
        if (bias_opts[i].has_value()) {
            auto bias = bias_opts[i].value();
            EP_HOST_ASSERT(bias.dim() == 2 and bias.is_contiguous());
            EP_HOST_ASSERT(bias.scalar_type() == x.scalar_type());
            EP_HOST_ASSERT(bias.size(0) == num_recv_tokens and bias.size(1) == hidden);
            bias_ptrs[i] = bias.data_ptr();
        }

    // Combine data
    torch::Tensor recv_x;
    if (out.has_value()) {
        // Already validated before the stream switch: the kernel writes it in place, so the
        // returned tensor shares the caller's storage (no copy, fixed address for graph replay).
        recv_x = out.value();
    } else {
        recv_x = torch::empty({num_recv_tokens, hidden}, x.options());
    }
    // 64-bit arithmetic, matching the dispatch-side guard (see comment there).
    const int64_t nch = num_channels, nr = num_ranks, nrt = config.num_max_nvl_chunked_recv_tokens;
    EP_HOST_ASSERT(nch * nr * sizeof(int) * 2 + // Queue head and tail
                           nch * nr * nrt * hidden * x.element_size() + // Data buffer
                           nch * nr * nrt * sizeof(int) + // Source index buffer
                           nch * nr * nrt * num_topk * sizeof(float) // Top-k weight buffer
                       <= static_cast<int64_t>(num_nvl_bytes));
    if (gather_index.has_value()) {
        intranode::combine_gather(
            at::cuda::ScalarTypeToCudaDataType(x.scalar_type()), recv_x.data_ptr(), x.data_ptr(),
            static_cast<int>(x.size(0)), bias_ptrs[0], bias_ptrs[1], src_idx.data_ptr<int>(),
            rank_prefix_matrix.data_ptr<int>(), send_head.data_ptr<int>(), num_recv_tokens,
            static_cast<int>(num_slots), hidden, buffer_ptrs_gpu, barrier_signal_ptrs_gpu, rank,
            num_ranks, comm_stream, gather_index->data_ptr<int>(),
            gather_topk_ids->data_ptr<int64_t>(), gather_weights->data_ptr<float>(),
            gather_topk, topk_weights_ptr, recv_topk_weights_ptr, num_topk);
    } else {
        const bool super_node_kernels = normal_mnnvl and num_ranks > 16;
        auto combine_launcher =
            super_node_kernels ? intranode::combine_super_node : intranode::combine;
        combine_launcher(
            at::cuda::ScalarTypeToCudaDataType(x.scalar_type()), recv_x.data_ptr(),
            recv_topk_weights_ptr, x.data_ptr(), topk_weights_ptr, bias_ptrs[0], bias_ptrs[1],
            src_idx.data_ptr<int>(), rank_prefix_matrix.data_ptr<int>(),
            channel_prefix_matrix.data_ptr<int>(), send_head.data_ptr<int>(), num_tokens,
            num_recv_tokens, hidden, num_topk, buffer_ptrs_gpu, rank, num_ranks, comm_stream,
            config.num_sms, config.num_max_nvl_chunked_send_tokens,
            config.num_max_nvl_chunked_recv_tokens);
    }

    // Wait streams
    std::optional<EventHandle> event;
    if (async) {
        event = EventHandle(comm_stream);
        for (auto &t : {x, src_idx, send_head, rank_prefix_matrix, channel_prefix_matrix, recv_x}) {
            t.record_stream(comm_stream);
            if (allocate_on_comm_stream)
                t.record_stream(compute_stream);
        }
        for (auto &to : {topk_weights, recv_topk_weights, bias_0, bias_1, gather_index,
                         gather_topk_ids, gather_weights, out, out_topk_weights}) {
            to.has_value() ? to->record_stream(comm_stream) : void();
            if (allocate_on_comm_stream)
                to.has_value() ? to->record_stream(compute_stream) : void();
        }
    } else {
        stream_wait(compute_stream, comm_stream);
    }

    // Switch back compute stream
    if (allocate_on_comm_stream)
        set_current_torch_stream(compute_stream);

    return {recv_x, recv_topk_weights, event};
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<torch::Tensor>,
           std::optional<torch::Tensor>, std::vector<int>, torch::Tensor, torch::Tensor,
           std::optional<torch::Tensor>, torch::Tensor, std::optional<torch::Tensor>, torch::Tensor,
           std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::optional<torch::Tensor>,
           std::optional<EventHandle>>
Buffer::internode_dispatch(const torch::Tensor &x, const std::optional<torch::Tensor> &x_scales,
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
                           const std::optional<torch::Tensor> &scatter_stats) {
#ifndef DISABLE_ROCSHMEM
    // In dispatch, CPU will busy-wait until GPU receive tensor size metadata from other ranks,
    // which can be quite long. If users of DeepEP need to execute other Python code on other
    // threads, such as KV transfer, their code will get stuck due to GIL unless we release GIL
    // here.
    pybind11::gil_scoped_release release;

    const int num_channels = config.num_sms / NUM_INTERNODE_DISPATCH_BLOCKS_PER_CHANNEL;
    EP_HOST_ASSERT(config.num_sms % NUM_INTERNODE_DISPATCH_BLOCKS_PER_CHANNEL == 0);
    EP_HOST_ASSERT(0 < get_num_rdma_ranks() and get_num_rdma_ranks() <= NUM_MAX_RDMA_PEERS);

    bool cached_mode = cached_rdma_channel_prefix_matrix.has_value();
    if (cached_mode) {
        EP_HOST_ASSERT(cached_rdma_channel_prefix_matrix.has_value());
        EP_HOST_ASSERT(cached_recv_rdma_rank_prefix_sum.has_value());
        EP_HOST_ASSERT(cached_gbl_channel_prefix_matrix.has_value());
        EP_HOST_ASSERT(cached_recv_gbl_rank_prefix_sum.has_value());
    } else {
        EP_HOST_ASSERT(num_tokens_per_rank.has_value());
        EP_HOST_ASSERT(num_tokens_per_rdma_rank.has_value());
        EP_HOST_ASSERT(num_tokens_per_expert.has_value());
    }

    // Type checks
    if (cached_mode) {
        EP_HOST_ASSERT(cached_rdma_channel_prefix_matrix->scalar_type() == torch::kInt32);
        EP_HOST_ASSERT(cached_recv_rdma_rank_prefix_sum->scalar_type() == torch::kInt32);
        EP_HOST_ASSERT(cached_gbl_channel_prefix_matrix->scalar_type() == torch::kInt32);
        EP_HOST_ASSERT(cached_recv_gbl_rank_prefix_sum->scalar_type() == torch::kInt32);
    } else {
        EP_HOST_ASSERT(num_tokens_per_rank->scalar_type() == torch::kInt32);
        EP_HOST_ASSERT(num_tokens_per_rdma_rank->scalar_type() == torch::kInt32);
        EP_HOST_ASSERT(num_tokens_per_expert->scalar_type() == torch::kInt32);
    }

    // Shape and contiguous checks
    EP_HOST_ASSERT(x.dim() == 2 and x.is_contiguous());
    EP_HOST_ASSERT((x.size(1) * x.element_size()) % sizeof(int4) == 0);
    if (cached_mode) {
        EP_HOST_ASSERT(cached_rdma_channel_prefix_matrix->dim() == 2 and
                           cached_rdma_channel_prefix_matrix->is_contiguous());
        EP_HOST_ASSERT(cached_rdma_channel_prefix_matrix->size(0) == num_rdma_ranks and
                           cached_rdma_channel_prefix_matrix->size(1) == num_channels);
        EP_HOST_ASSERT(cached_recv_rdma_rank_prefix_sum->dim() == 1 and
                           cached_recv_rdma_rank_prefix_sum->is_contiguous());
        EP_HOST_ASSERT(cached_recv_rdma_rank_prefix_sum->size(0) == num_rdma_ranks);
        EP_HOST_ASSERT(cached_gbl_channel_prefix_matrix->dim() == 2 and
                           cached_gbl_channel_prefix_matrix->is_contiguous());
        EP_HOST_ASSERT(cached_gbl_channel_prefix_matrix->size(0) == num_ranks and
                           cached_gbl_channel_prefix_matrix->size(1) == num_channels);
        EP_HOST_ASSERT(cached_recv_gbl_rank_prefix_sum->dim() == 1 and
                           cached_recv_gbl_rank_prefix_sum->is_contiguous());
        EP_HOST_ASSERT(cached_recv_gbl_rank_prefix_sum->size(0) == num_ranks);
    } else {
        EP_HOST_ASSERT(num_tokens_per_rank->dim() == 1 and
                           num_tokens_per_rank->is_contiguous());
        EP_HOST_ASSERT(num_tokens_per_rdma_rank->dim() == 1 and
                           num_tokens_per_rdma_rank->is_contiguous());
        EP_HOST_ASSERT(num_tokens_per_expert->dim() == 1 and
                           num_tokens_per_expert->is_contiguous());
        EP_HOST_ASSERT(num_tokens_per_rank->size(0) == num_ranks);
        EP_HOST_ASSERT(num_tokens_per_rdma_rank->size(0) == num_rdma_ranks);
        EP_HOST_ASSERT(num_tokens_per_expert->size(0) % num_ranks == 0);
        EP_HOST_ASSERT(num_tokens_per_expert->size(0) / num_ranks <= NUM_MAX_LOCAL_EXPERTS);
    }

    auto num_tokens = static_cast<int>(x.size(0)), hidden = static_cast<int>(x.size(1)),
         hidden_int4       = static_cast<int>(x.size(1) * x.element_size() / sizeof(int4));
    auto num_experts       = cached_mode ? 0 : static_cast<int>(num_tokens_per_expert->size(0)),
         num_local_experts = num_experts / num_ranks;

    // Top-k checks
    int      num_topk         = 0;
    int64_t *topk_idx_ptr     = nullptr;
    float   *topk_weights_ptr = nullptr;
    EP_HOST_ASSERT(topk_idx.has_value() == topk_weights.has_value());
    if (topk_idx.has_value()) {
        num_topk = static_cast<int>(topk_idx->size(1));
        EP_HOST_ASSERT(num_experts > 0);
        EP_HOST_ASSERT(topk_idx->dim() == 2 and topk_idx->is_contiguous());
        EP_HOST_ASSERT(topk_weights->dim() == 2 and topk_weights->is_contiguous());
        EP_HOST_ASSERT(num_tokens == topk_idx->size(0) and num_tokens == topk_weights->size(0));
        EP_HOST_ASSERT(num_topk == topk_weights->size(1));
        EP_HOST_ASSERT(topk_weights->scalar_type() == torch::kFloat32);
        topk_idx_ptr     = topk_idx->data_ptr<int64_t>();
        topk_weights_ptr = topk_weights->data_ptr<float>();
    }
    EP_HOST_ASSERT(num_worst_tokens >= 0);
    if (not cached_mode and num_worst_tokens > 0) {
        // Graph replay cannot repair a missing route table or resize its outputs on the host.
        EP_HOST_ASSERT(topk_idx.has_value() and topk_weights.has_value());
    }

    // FP8 scales checks
    float *x_scales_ptr = nullptr;
    int    num_scales = 0, scale_token_stride = 0, scale_hidden_stride = 0;
    if (x_scales.has_value()) {
        EP_HOST_ASSERT(x.element_size() == 1);
        EP_HOST_ASSERT(x_scales->scalar_type() == torch::kFloat32 or
                           x_scales->scalar_type() == torch::kInt);
        EP_HOST_ASSERT(x_scales->dim() == 2);
        EP_HOST_ASSERT(x_scales->size(0) == num_tokens);
        num_scales          = x_scales->dim() == 1 ? 1 : static_cast<int>(x_scales->size(1));
        x_scales_ptr        = static_cast<float *>(x_scales->data_ptr());
        scale_token_stride  = static_cast<int>(x_scales->stride(0));
        scale_hidden_stride = static_cast<int>(x_scales->stride(1));
    }

    EP_HOST_ASSERT(scatter_x.has_value() == scatter_output_index.has_value());
    EP_HOST_ASSERT(scatter_x or (not scatter_m_indices and not scatter_topk_weights));
    EP_HOST_ASSERT(not drop_on_overflow or scatter_x.has_value());
    EP_HOST_ASSERT(not scatter_stats.has_value() or (drop_on_overflow and scatter_x.has_value()));
    if (scatter_x) {
        EP_HOST_ASSERT(not x_scales and x.is_cuda() and x.scalar_type() == torch::kBFloat16);
        EP_HOST_ASSERT(scatter_output_index->dim() == 2);
        const int scatter_topk = cached_mode ? static_cast<int>(scatter_output_index->size(1)) : num_topk;
        EP_HOST_ASSERT(scatter_topk > 0 and scatter_topk <= kWarpSize and expert_alignment > 0);
        EP_HOST_ASSERT(std::min(scatter_topk, num_rdma_ranks) <= internode::kMaxTopkRDMARanks);
        EP_HOST_ASSERT(num_experts % num_ranks == 0 and num_local_experts <= kWarpSize);
        if (cached_mode) {
            // Replay has no routing tensors: the existing index completely describes placement.
            EP_HOST_ASSERT(not scatter_m_indices and not scatter_topk_weights);
            EP_HOST_ASSERT(scatter_output_index->size(0) == cached_num_recv_tokens);
        } else {
            EP_HOST_ASSERT(topk_idx->device() == x.device() and topk_weights->device() == x.device());
        }
        for (const auto &t : {scatter_x, scatter_output_index, scatter_m_indices,
                              scatter_topk_weights, scatter_stats})
            EP_HOST_ASSERT(not t or (t->device() == x.device() and t->is_contiguous()));
        EP_HOST_ASSERT(scatter_x->dim() == 2 and scatter_x->size(1) == hidden and
                       scatter_x->scalar_type() == torch::kBFloat16 and
                       scatter_x->size(0) <= std::numeric_limits<int>::max());
        EP_HOST_ASSERT(scatter_output_index->dim() == 2 and scatter_output_index->size(1) == scatter_topk and
                       scatter_output_index->scalar_type() == torch::kInt32);
        EP_HOST_ASSERT(not scatter_m_indices or (scatter_m_indices->dim() == 1 and
                       scatter_m_indices->scalar_type() == torch::kInt32));
        EP_HOST_ASSERT(not scatter_topk_weights or (scatter_topk_weights->dim() == 1 and
                       scatter_topk_weights->scalar_type() == torch::kFloat32));
        if (drop_on_overflow and not cached_mode) {
            // Fixed-capacity destinations cannot grow after the notified counts arrive.
            EP_HOST_ASSERT(scatter_x->size(0) > 0);
            EP_HOST_ASSERT(not scatter_m_indices or
                           scatter_m_indices->numel() >= scatter_x->size(0));
            EP_HOST_ASSERT(not scatter_topk_weights or
                           scatter_topk_weights->numel() >= scatter_x->size(0));
            if (scatter_stats) {
                EP_HOST_ASSERT(scatter_stats->scalar_type() == torch::kInt32 and
                               scatter_stats->dim() == 2);
                EP_HOST_ASSERT(scatter_stats->size(0) == 4 and
                               scatter_stats->size(1) == num_local_experts);
            }
        }
        if (not cached_mode and num_worst_tokens > 0) {
            // Every replay sees the same addresses. The route table covers worst-case received
            // tokens; the expert-major table covers K routes per token plus alignment padding.
            EP_HOST_ASSERT(scatter_output_index->size(0) >= num_worst_tokens);
            EP_HOST_ASSERT(not scatter_m_indices or
                           scatter_m_indices->numel() >= scatter_x->size(0));
            EP_HOST_ASSERT(not scatter_topk_weights or
                           scatter_topk_weights->numel() >= scatter_x->size(0));
            if (not drop_on_overflow) {
                const int64_t required_rows = static_cast<int64_t>(num_worst_tokens) * num_topk +
                    static_cast<int64_t>(num_local_experts) * (expert_alignment - 1);
                EP_HOST_ASSERT(scatter_x->size(0) >= required_rows);
            }
        }
    }

    // Allocate all tensors on comm stream if set
    // NOTES: do not allocate tensors upfront!
    auto compute_stream = get_current_torch_stream();
    if (allocate_on_comm_stream) {
        EP_HOST_ASSERT(previous_event.has_value() and async);
        set_current_torch_stream(comm_stream);
    }

    // Wait previous tasks to be finished
    if (previous_event.has_value()) {
        stream_wait(comm_stream, previous_event.value());
    } else {
        stream_wait(comm_stream, compute_stream);
    }

    // Create handles (only return for non-cached mode)
    int              num_recv_tokens = -1, num_rdma_recv_tokens = -1;
    auto             rdma_channel_prefix_matrix = torch::Tensor();
    auto             recv_rdma_rank_prefix_sum  = torch::Tensor();
    auto             gbl_channel_prefix_matrix  = torch::Tensor();
    auto             recv_gbl_rank_prefix_sum   = torch::Tensor();
    std::vector<int> num_recv_tokens_per_expert_list;

    internode::ScatterArgs scatter{};
    std::optional<torch::Tensor> scatter_counters, scatter_limits;
    if (scatter_x) {
        scatter.topk = cached_mode ? static_cast<int>(scatter_output_index->size(1)) : num_topk;
        if (not cached_mode) {
            scatter_counters = torch::empty({num_local_experts}, x.options().dtype(torch::kInt32));
            scatter.counters = scatter_counters->data_ptr<int>();
            if (drop_on_overflow) {
                // notify_dispatch publishes the exclusive valid-row limit for each local expert.
                scatter_limits = torch::empty({num_local_experts}, x.options().dtype(torch::kInt32));
                scatter.limits = scatter_limits->data_ptr<int>();
            }
        }
    }

    // Barrier or send sizes
    if (cached_mode) {
        num_recv_tokens            = cached_num_recv_tokens;
        num_rdma_recv_tokens       = cached_num_rdma_recv_tokens;
        rdma_channel_prefix_matrix = cached_rdma_channel_prefix_matrix.value();
        recv_rdma_rank_prefix_sum  = cached_recv_rdma_rank_prefix_sum.value();
        gbl_channel_prefix_matrix  = cached_gbl_channel_prefix_matrix.value();
        recv_gbl_rank_prefix_sum   = cached_recv_gbl_rank_prefix_sum.value();

        EP_HOST_ASSERT(num_rdma_bytes >= config.get_rdma_buffer_size_hint(hidden_int4 * sizeof(int4), num_ranks));
        // Just a barrier and clean flags
        internode::cached_notify(
            hidden_int4, num_scales, num_topk, num_topk, num_ranks, num_channels, 0, nullptr,
            nullptr, nullptr, nullptr, rdma_buffer_ptr, rdma_buffer_ptr_hdp, config.num_max_rdma_chunked_recv_tokens,
            buffer_ptrs_gpu, config.num_max_nvl_chunked_recv_tokens, barrier_signal_ptrs_gpu, rank,
            comm_stream, config.get_rdma_buffer_size_hint(hidden_int4 * sizeof(int4), num_ranks),
            num_nvl_bytes, true, low_latency_mode);
    } else {
        rdma_channel_prefix_matrix =
            torch::empty({num_rdma_ranks, num_channels},
                         torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
        recv_rdma_rank_prefix_sum = torch::empty(
            {num_rdma_ranks}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
        gbl_channel_prefix_matrix =
            torch::empty({num_ranks, num_channels},
                         torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
        // One private trailing entry carries num_worst_tokens from notify to dispatch. Return
        // the original [num_ranks] view so the handle layout and cached checks stay unchanged.
        auto recv_gbl_rank_prefix_sum_storage = torch::empty(
            {num_ranks + 1}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
        recv_gbl_rank_prefix_sum = recv_gbl_rank_prefix_sum_storage.slice(0, 0, num_ranks);

        // Send sizes
        *moe_recv_counter = -1, *moe_recv_rdma_counter = -1;
        for (int i = 0; i < num_local_experts; ++i)
            moe_recv_expert_counter[i] = -1;
        internode::notify_dispatch(
            num_tokens_per_rank->data_ptr<int>(), moe_recv_counter_mapped, num_ranks,
            num_tokens_per_rdma_rank->data_ptr<int>(), moe_recv_rdma_counter_mapped,
            num_tokens_per_expert->data_ptr<int>(), moe_recv_expert_counter_mapped, num_experts,
            is_token_in_rank.data_ptr<bool>(), num_tokens, num_worst_tokens, num_channels, hidden_int4, num_scales,
            num_topk, expert_alignment, rdma_channel_prefix_matrix.data_ptr<int>(),
            recv_rdma_rank_prefix_sum.data_ptr<int>(), gbl_channel_prefix_matrix.data_ptr<int>(),
            recv_gbl_rank_prefix_sum.data_ptr<int>(), rdma_buffer_ptr, rdma_buffer_ptr_hdp,
            config.num_max_rdma_chunked_recv_tokens, buffer_ptrs_gpu,
            config.num_max_nvl_chunked_recv_tokens, barrier_signal_ptrs_gpu, rank, comm_stream,
            config.get_rdma_buffer_size_hint(hidden_int4 * sizeof(int4), num_ranks), num_nvl_bytes,
            low_latency_mode, scatter.counters, scatter.limits,
            scatter_stats ? scatter_stats->data_ptr<int>() : nullptr,
            drop_on_overflow ? static_cast<int>(scatter_x->size(0)) : 0);

        if (num_worst_tokens > 0) {
            // CUDA-graph mode: all sizes stay on the device and outputs use the caller's bound.
            num_recv_tokens = num_worst_tokens;
            num_rdma_recv_tokens = num_worst_tokens;
        } else {
            // Synchronize total received tokens and tokens per expert
            auto start_time = std::chrono::high_resolution_clock::now();
            while (true) {
                // Read total count
                num_recv_tokens      = static_cast<int>(*moe_recv_counter);
                num_rdma_recv_tokens = static_cast<int>(*moe_recv_rdma_counter);

                // Read per-expert count
                bool ready = (num_recv_tokens >= 0) and (num_rdma_recv_tokens >= 0);
                for (int i = 0; i < num_local_experts and ready; ++i)
                    ready &= moe_recv_expert_counter[i] >= 0;

                if (ready)
                    break;

                // Timeout check
                if (std::chrono::duration_cast<std::chrono::seconds>(
                        std::chrono::high_resolution_clock::now() - start_time)
                        .count() > get_num_cpu_timeout_secs()) {
                    printf("Global rank: %d, num_recv_tokens: %d, num_rdma_recv_tokens: %d\n", rank,
                           num_recv_tokens, num_rdma_recv_tokens);
                    for (int i = 0; i < num_local_experts; ++i)
                        printf("moe_recv_expert_counter[%d]: %d\n", i, moe_recv_expert_counter[i]);
                    throw std::runtime_error("DeepEP error: timeout (dispatch CPU)");
                }
            }
            num_recv_tokens_per_expert_list =
                std::vector<int>(moe_recv_expert_counter, moe_recv_expert_counter + num_local_experts);
        }
    }

    if (scatter_x) {
        // Overflow grants are already capped by notify_dispatch. The fixed capacity, rather than
        // their sum, is the valid replay/index bound; all other paths retain the sized-from-counts
        // behavior. Only the route-major output index may grow in fixed-capacity mode.
        int64_t rows = (cached_mode or drop_on_overflow or num_worst_tokens > 0)
            ? scatter_x->size(0) : 0;
        if (not cached_mode) {
            if (not drop_on_overflow and num_worst_tokens == 0) {
                for (int count : num_recv_tokens_per_expert_list)
                    rows += count;
            }
            EP_HOST_ASSERT(rows <= std::numeric_limits<int>::max());
            // Caller buffers belong to the compute stream. A growing resize may enqueue a copy.
            if (allocate_on_comm_stream)
                set_current_torch_stream(compute_stream);
            const bool grow = scatter_x->size(0) < rows or scatter_output_index->size(0) < num_recv_tokens or
                              (scatter_m_indices and scatter_m_indices->numel() < rows) or
                              (scatter_topk_weights and scatter_topk_weights->numel() < std::max(rows, scatter_x->size(0)));
            if (not drop_on_overflow) {
                if (scatter_x->size(0) < rows)
                    scatter_x->resize_({rows, hidden});
                if (scatter_m_indices and scatter_m_indices->numel() < rows)
                    scatter_m_indices->resize_({rows});
                if (scatter_topk_weights and scatter_topk_weights->numel() < scatter_x->size(0))
                    scatter_topk_weights->resize_({scatter_x->size(0)});
            }
            scatter_output_index->resize_({num_recv_tokens, num_topk});
            if (allocate_on_comm_stream)
                set_current_torch_stream(comm_stream);
            if (grow)
                stream_wait(comm_stream, compute_stream);
        }

        // Cached replay keeps both capacities and all existing routing metadata unchanged.
        scatter.rows = static_cast<int>(rows);
        scatter.x = static_cast<int4 *>(scatter_x->data_ptr());
        scatter.index = scatter_output_index->data_ptr<int>();
        if (not cached_mode and scatter_m_indices and scatter_m_indices->numel()) {
            scatter.m_indices = scatter_m_indices->data_ptr<int>();
            CUDA_CHECK(hipMemsetAsync(scatter.m_indices, 0xff, scatter_m_indices->nbytes(), comm_stream));
        }
        if (not cached_mode and scatter_topk_weights and scatter_topk_weights->numel()) {
            scatter.weights = scatter_topk_weights->data_ptr<float>();
            CUDA_CHECK(hipMemsetAsync(scatter.weights, 0, scatter_topk_weights->nbytes(), comm_stream));
        }
    }

    // Allocate new tensors
    auto recv_x                          = torch::empty({num_recv_tokens, hidden}, x.options());
    auto recv_topk_idx                   = std::optional<torch::Tensor>(),
         recv_topk_weights               = std::optional<torch::Tensor>(),
         recv_x_scales                   = std::optional<torch::Tensor>();
    auto recv_src_meta                   = std::optional<torch::Tensor>();
    auto recv_rdma_channel_prefix_matrix = std::optional<torch::Tensor>();
    auto recv_gbl_channel_prefix_matrix  = std::optional<torch::Tensor>();
    auto send_rdma_head                  = std::optional<torch::Tensor>();
    auto send_nvl_head                   = std::optional<torch::Tensor>();
    if (not cached_mode) {
        recv_src_meta = torch::empty(
            {num_recv_tokens, internode::get_source_meta_bytes()},
            torch::TensorOptions().dtype(torch::kByte).device(torch::kCUDA));
        recv_rdma_channel_prefix_matrix =
            torch::empty({num_rdma_ranks, num_channels},
                         torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
        recv_gbl_channel_prefix_matrix =
            torch::empty({num_ranks, num_channels},
                         torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
        send_rdma_head =
            torch::empty({num_tokens, num_rdma_ranks},
                         torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
        send_nvl_head =
            torch::empty({num_rdma_recv_tokens, NUM_MAX_NVL_PEERS},
                         torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    }

    // Assign pointers
    int64_t *recv_topk_idx_ptr     = nullptr;
    float   *recv_topk_weights_ptr = nullptr;
    float   *recv_x_scales_ptr     = nullptr;
    if (topk_idx.has_value()) {
        recv_topk_idx         = torch::empty({num_recv_tokens, num_topk}, topk_idx->options());
        recv_topk_weights     = torch::empty({num_recv_tokens, num_topk}, topk_weights->options());
        recv_topk_idx_ptr     = recv_topk_idx->data_ptr<int64_t>();
        recv_topk_weights_ptr = recv_topk_weights->data_ptr<float>();
    }
    if (x_scales.has_value()) {
        recv_x_scales     = x_scales->dim() == 1
                                ? torch::empty({num_recv_tokens}, x_scales->options())
                                : torch::empty({num_recv_tokens, num_scales}, x_scales->options());
        recv_x_scales_ptr = static_cast<float *>(recv_x_scales->data_ptr());
    }

    // Launch data dispatch
    // NOTES: the buffer size checks are moved into the `.cu` file
    internode::dispatch(
        recv_x.data_ptr(), recv_x_scales_ptr, recv_topk_idx_ptr, recv_topk_weights_ptr,
        cached_mode ? nullptr : recv_src_meta->data_ptr(), x.data_ptr(), x_scales_ptr, topk_idx_ptr,
        topk_weights_ptr, cached_mode ? nullptr : send_rdma_head->data_ptr<int>(),
        cached_mode ? nullptr : send_nvl_head->data_ptr<int>(),
        cached_mode ? nullptr : recv_rdma_channel_prefix_matrix->data_ptr<int>(),
        cached_mode ? nullptr : recv_gbl_channel_prefix_matrix->data_ptr<int>(),
        rdma_channel_prefix_matrix.data_ptr<int>(), recv_rdma_rank_prefix_sum.data_ptr<int>(),
        gbl_channel_prefix_matrix.data_ptr<int>(), recv_gbl_rank_prefix_sum.data_ptr<int>(),
        is_token_in_rank.data_ptr<bool>(), num_tokens, hidden_int4, num_scales, num_topk,
        num_experts, scale_token_stride, scale_hidden_stride, rdma_buffer_ptr, rdma_buffer_ptr_hdp,
        config.num_max_rdma_chunked_send_tokens, config.num_max_rdma_chunked_recv_tokens,
        buffer_ptrs_gpu, config.num_max_nvl_chunked_send_tokens,
        config.num_max_nvl_chunked_recv_tokens, rank, num_ranks, cached_mode, comm_stream,
        num_channels, low_latency_mode, rdma_atomic_set, scatter);

    // Wait streams
    std::optional<EventHandle> event;
    if (async) {
        event = EventHandle(comm_stream);
        for (auto &t :
             {x, is_token_in_rank, recv_x, rdma_channel_prefix_matrix, recv_rdma_rank_prefix_sum,
              gbl_channel_prefix_matrix, recv_gbl_rank_prefix_sum}) {
            t.record_stream(comm_stream);
            if (allocate_on_comm_stream)
                t.record_stream(compute_stream);
        }
        for (auto &to :
             {x_scales, topk_idx, topk_weights, num_tokens_per_rank, num_tokens_per_rdma_rank,
              num_tokens_per_expert, cached_rdma_channel_prefix_matrix,
              cached_recv_rdma_rank_prefix_sum, cached_gbl_channel_prefix_matrix,
              cached_recv_gbl_rank_prefix_sum, recv_topk_idx, recv_topk_weights, recv_x_scales,
              recv_rdma_channel_prefix_matrix, recv_gbl_channel_prefix_matrix, send_rdma_head,
              send_nvl_head, recv_src_meta, scatter_x, scatter_output_index, scatter_m_indices,
              scatter_topk_weights, scatter_stats, scatter_counters, scatter_limits}) {
            to.has_value() ? to->record_stream(comm_stream) : void();
            if (allocate_on_comm_stream)
                to.has_value() ? to->record_stream(compute_stream) : void();
        }
    } else {
        stream_wait(compute_stream, comm_stream);
    }

    // Switch back compute stream
    if (allocate_on_comm_stream)
        set_current_torch_stream(compute_stream);

    // Return values
    return {recv_x,
            recv_x_scales,
            recv_topk_idx,
            recv_topk_weights,
            num_recv_tokens_per_expert_list,
            rdma_channel_prefix_matrix,
            gbl_channel_prefix_matrix,
            recv_rdma_channel_prefix_matrix,
            recv_rdma_rank_prefix_sum,
            recv_gbl_channel_prefix_matrix,
            recv_gbl_rank_prefix_sum,
            recv_src_meta,
            send_rdma_head,
            send_nvl_head,
            event};
#else
    EP_HOST_ASSERT(false and "rocSHMEM is disabled during compilation, please install rocSHMEM by "
                              "following docs/install_dependencies.md");
    return {};
#endif
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<EventHandle>>
Buffer::internode_combine(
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
    const std::optional<torch::Tensor> &out_topk_weights) {
#ifndef DISABLE_ROCSHMEM
    const int num_channels = config.num_sms / NUM_INTERNODE_DISPATCH_BLOCKS_PER_CHANNEL;
    EP_HOST_ASSERT(config.num_sms % NUM_INTERNODE_DISPATCH_BLOCKS_PER_CHANNEL == 0);

    // Shape and contiguous checks
    EP_HOST_ASSERT(x.dim() == 2 and x.is_contiguous());
    EP_HOST_ASSERT(src_meta.dim() == 2 and src_meta.is_contiguous() and
                       src_meta.scalar_type() == torch::kByte);
    EP_HOST_ASSERT(is_combined_token_in_rank.dim() == 2 and
                       is_combined_token_in_rank.is_contiguous() and
                       is_combined_token_in_rank.scalar_type() == torch::kBool);
    EP_HOST_ASSERT(rdma_channel_prefix_matrix.dim() == 2 and
                       rdma_channel_prefix_matrix.is_contiguous() and
                       rdma_channel_prefix_matrix.scalar_type() == torch::kInt32);
    EP_HOST_ASSERT(rdma_rank_prefix_sum.dim() == 1 and rdma_rank_prefix_sum.is_contiguous() and
                       rdma_rank_prefix_sum.scalar_type() == torch::kInt32);
    EP_HOST_ASSERT(gbl_channel_prefix_matrix.dim() == 2 and
                       gbl_channel_prefix_matrix.is_contiguous() and
                       gbl_channel_prefix_matrix.scalar_type() == torch::kInt32);
    EP_HOST_ASSERT(gbl_rank_prefix_sum.dim() == 1 and gbl_rank_prefix_sum.is_contiguous() and
                       gbl_rank_prefix_sum.scalar_type() == torch::kInt32);
    EP_HOST_ASSERT(combined_rdma_head.dim() == 2 and combined_rdma_head.is_contiguous() and
                       combined_rdma_head.scalar_type() == torch::kInt32);
    EP_HOST_ASSERT(combined_nvl_head.dim() == 2 and combined_nvl_head.is_contiguous() and
                       combined_nvl_head.scalar_type() == torch::kInt32);

    auto num_tokens = static_cast<int>(x.size(0)), hidden = static_cast<int>(x.size(1)),
         hidden_int4         = static_cast<int>(x.size(1) * x.element_size() / sizeof(int4));
    auto num_combined_tokens = static_cast<int>(is_combined_token_in_rank.size(0));
    EP_HOST_ASSERT((hidden * x.element_size()) % sizeof(int4) == 0);
    EP_HOST_ASSERT(src_meta.size(1) ==
                       internode::get_source_meta_bytes());
    EP_HOST_ASSERT(is_combined_token_in_rank.size(1) == num_ranks);
    EP_HOST_ASSERT(rdma_channel_prefix_matrix.size(0) == num_rdma_ranks and
                       rdma_channel_prefix_matrix.size(1) == num_channels);
    EP_HOST_ASSERT(rdma_rank_prefix_sum.size(0) == num_rdma_ranks);
    EP_HOST_ASSERT(gbl_channel_prefix_matrix.size(0) == num_ranks and
                       gbl_channel_prefix_matrix.size(1) == num_channels);
    EP_HOST_ASSERT(gbl_rank_prefix_sum.size(0) == num_ranks);
    EP_HOST_ASSERT(combined_rdma_head.dim() == 2 and
                       combined_rdma_head.size(0) == num_combined_tokens and
                       combined_rdma_head.size(1) == num_rdma_ranks);
    EP_HOST_ASSERT(combined_nvl_head.dim() == 2 and
                       combined_nvl_head.size(1) == NUM_MAX_NVL_PEERS);

    internode::GatherArgs gather{};
    EP_HOST_ASSERT(gather_index.has_value() == gather_topk_ids.has_value() and
                   gather_index.has_value() == gather_weights.has_value());
    if (gather_index) {
        // Fused gather is BF16-only, but it also accepts the routing-weight gradient used by
        // the training backward path. Bias remains unsupported by the internode kernel.
        EP_HOST_ASSERT(x.is_cuda() and x.scalar_type() == torch::kBFloat16 and not bias_0 and not bias_1);
        EP_HOST_ASSERT(gather_index->dim() == 2 and gather_index->size(0) == src_meta.size(0) and
                       gather_index->scalar_type() == torch::kInt32);
        EP_HOST_ASSERT(gather_topk_ids->scalar_type() == torch::kInt64 and
                       gather_weights->scalar_type() == torch::kFloat32);
        EP_HOST_ASSERT(gather_index->size(1) > 0 and gather_index->size(1) <= kWarpSize);
        EP_HOST_ASSERT(std::min(static_cast<int>(gather_index->size(1)), num_rdma_ranks) <= internode::kMaxTopkRDMARanks);
        for (const auto &t : {gather_index, gather_topk_ids, gather_weights})
            EP_HOST_ASSERT(t->device() == x.device() and t->is_contiguous() and t->sizes() == gather_index->sizes());
        EP_HOST_ASSERT(x.size(0) <= std::numeric_limits<int>::max() and
                       src_meta.size(0) <= std::numeric_limits<int>::max() and src_meta.device() == x.device());
        gather = {gather_index->data_ptr<int>(), gather_topk_ids->data_ptr<int64_t>(), gather_weights->data_ptr<float>(),
                  static_cast<int>(gather_index->size(1)), static_cast<int>(x.size(0))};
        // The transport counts received tokens, not the expanded, padded expert rows.
        num_tokens = static_cast<int>(src_meta.size(0));
    }

    // Validate all caller inputs before switching the current stream. Otherwise an exception can
    // leave the caller on the communication stream when allocate_on_comm_stream is enabled.
    int    num_topk         = 0;
    float *topk_weights_ptr = nullptr;
    if (topk_weights.has_value()) {
        EP_HOST_ASSERT(topk_weights->is_contiguous() and topk_weights->device() == x.device());
        EP_HOST_ASSERT(topk_weights->scalar_type() == torch::kFloat32);
        if (gather_index) {
            // combine_gather receives one gradient per expert-major row. The kernel maps it
            // back to [token, top-k] through gather_index while sending the route data.
            EP_HOST_ASSERT(topk_weights->dim() == 1 and topk_weights->size(0) == x.size(0));
            num_topk = static_cast<int>(gather_index->size(1));
        } else {
            EP_HOST_ASSERT(topk_weights->dim() == 2 and topk_weights->size(0) == num_tokens);
            num_topk = static_cast<int>(topk_weights->size(1));
        }
        // The combine kernels assign one top-k column per lane; wider inputs would be left unwritten.
        EP_HOST_ASSERT(num_topk <= kWarpSize);
        topk_weights_ptr = topk_weights->data_ptr<float>();
    }

    // Validate caller-owned outputs before switching streams. The kernel writes them in place and
    // returns tensors sharing their storage, so no result allocation or device-to-device copy is
    // needed. This is also required for fixed-address use cases such as graph replay.
    if (out.has_value()) {
        EP_HOST_ASSERT(out->dim() == 2 and out->is_contiguous());
        EP_HOST_ASSERT(out->size(0) == num_combined_tokens and out->size(1) == hidden);
        EP_HOST_ASSERT(out->scalar_type() == x.scalar_type() and out->device() == x.device());
    }
    if (out_topk_weights.has_value()) {
        EP_HOST_ASSERT(topk_weights.has_value());
        EP_HOST_ASSERT(out_topk_weights->dim() == 2 and out_topk_weights->is_contiguous());
        EP_HOST_ASSERT(out_topk_weights->size(0) == num_combined_tokens and
                       out_topk_weights->size(1) == num_topk);
        EP_HOST_ASSERT(out_topk_weights->scalar_type() == torch::kFloat32 and
                       out_topk_weights->device() == x.device());
    }

    // Allocate all tensors on comm stream if set
    // NOTES: do not allocate tensors upfront!
    auto compute_stream = get_current_torch_stream();
    if (allocate_on_comm_stream) {
        EP_HOST_ASSERT(previous_event.has_value() and async);
        set_current_torch_stream(comm_stream);
    }

    // Wait previous tasks to be finished
    if (previous_event.has_value()) {
        stream_wait(comm_stream, previous_event.value());
    } else {
        stream_wait(comm_stream, compute_stream);
    }

    auto   combined_topk_weights     = std::optional<torch::Tensor>();
    float *combined_topk_weights_ptr = nullptr;
    if (topk_weights.has_value()) {
        combined_topk_weights = out_topk_weights.has_value()
            ? out_topk_weights.value()
            : torch::empty({num_combined_tokens, num_topk}, topk_weights->options());
        combined_topk_weights_ptr = combined_topk_weights->data_ptr<float>();
    }

    // Extra check for avoid-dead-lock design
    EP_HOST_ASSERT(config.num_max_nvl_chunked_recv_tokens % num_rdma_ranks == 0);
    EP_HOST_ASSERT(config.num_max_nvl_chunked_send_tokens <=
                       config.num_max_nvl_chunked_recv_tokens / num_rdma_ranks);
    EP_HOST_ASSERT(num_rdma_bytes >= config.get_rdma_buffer_size_hint(hidden_int4 * sizeof(int4), num_ranks));

    // Launch barrier and reset queue head and tail
    internode::cached_notify(
        hidden_int4, 0, 0, num_topk, num_ranks, num_channels, num_combined_tokens,
        combined_rdma_head.data_ptr<int>(), rdma_channel_prefix_matrix.data_ptr<int>(),
        rdma_rank_prefix_sum.data_ptr<int>(), combined_nvl_head.data_ptr<int>(), rdma_buffer_ptr, rdma_buffer_ptr_hdp,
        config.num_max_rdma_chunked_recv_tokens, buffer_ptrs_gpu,
        config.num_max_nvl_chunked_recv_tokens, barrier_signal_ptrs_gpu, rank, comm_stream,
        config.get_rdma_buffer_size_hint(hidden_int4 * sizeof(int4), num_ranks), num_nvl_bytes,
        false, low_latency_mode);

    // Assign bias pointers
    auto  bias_opts    = std::vector<std::optional<torch::Tensor>>({bias_0, bias_1});
    void *bias_ptrs[2] = {nullptr, nullptr};
    for (int i = 0; i < 2; ++i)
        if (bias_opts[i].has_value()) {
            EP_HOST_ASSERT(false and "bias is not supported in internode combine");
            auto bias = bias_opts[i].value();
            EP_HOST_ASSERT(bias.dim() == 2 and bias.is_contiguous());
            EP_HOST_ASSERT(bias.scalar_type() == x.scalar_type());
            EP_HOST_ASSERT(bias.size(0) == num_combined_tokens and bias.size(1) == hidden);
            bias_ptrs[i] = bias.data_ptr();
        }

    // Launch data combine
    auto combined_x = out.has_value()
        ? out.value()
        : torch::empty({num_combined_tokens, hidden}, x.options());
    internode::combine(
        at::cuda::ScalarTypeToCudaDataType(x.scalar_type()), combined_x.data_ptr(),
        combined_topk_weights_ptr, is_combined_token_in_rank.data_ptr<bool>(), x.data_ptr(),
        topk_weights_ptr, bias_ptrs[0], bias_ptrs[1], combined_rdma_head.data_ptr<int>(),
        combined_nvl_head.data_ptr<int>(), src_meta.data_ptr(),
        rdma_channel_prefix_matrix.data_ptr<int>(), rdma_rank_prefix_sum.data_ptr<int>(),
        gbl_channel_prefix_matrix.data_ptr<int>(), gbl_rank_prefix_sum.data_ptr<int>(),
        num_tokens, num_combined_tokens, hidden,
        num_topk, rdma_buffer_ptr, rdma_buffer_ptr_hdp, config.num_max_rdma_chunked_send_tokens,
        config.num_max_rdma_chunked_recv_tokens, buffer_ptrs_gpu,
        config.num_max_nvl_chunked_send_tokens, config.num_max_nvl_chunked_recv_tokens, rank,
        num_ranks, comm_stream, num_channels, low_latency_mode, rdma_atomic_set, gather);

    // Wait streams
    std::optional<EventHandle> event;
    if (async) {
        event = EventHandle(comm_stream);
        for (auto &t : {x, src_meta, is_combined_token_in_rank, rdma_channel_prefix_matrix,
                        rdma_rank_prefix_sum, gbl_channel_prefix_matrix, gbl_rank_prefix_sum,
                        combined_x, combined_rdma_head, combined_nvl_head}) {
            t.record_stream(comm_stream);
            if (allocate_on_comm_stream)
                t.record_stream(compute_stream);
        }
        for (auto &to : {topk_weights, combined_topk_weights, bias_0, bias_1,
                         gather_index, gather_topk_ids, gather_weights, out, out_topk_weights}) {
            to.has_value() ? to->record_stream(comm_stream) : void();
            if (allocate_on_comm_stream)
                to.has_value() ? to->record_stream(compute_stream) : void();
        }
    } else {
        stream_wait(compute_stream, comm_stream);
    }

    // Switch back compute stream
    if (allocate_on_comm_stream)
        set_current_torch_stream(compute_stream);

    // Return values
    return {combined_x, combined_topk_weights, event};
#else
    EP_HOST_ASSERT(false and "rocSHMEM is disabled during compilation, please install rocSHMEM by "
                              "following docs/install_dependencies.md");
    return {};
#endif
}

#ifndef DISABLE_ROCSHMEM
void Buffer::clean_low_latency_buffer(int num_max_dispatch_tokens_per_rank,
                                      int hidden, int num_experts,
                                      int quant_group_size, int num_topk) {
    EP_HOST_ASSERT(low_latency_mode);

    auto layout = LowLatencyLayout(rdma_buffer_ptr, rdma_buffer_ptr_hdp, num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts,
                                   quant_group_size, enable_ll_layered_opt,
                                   ll_layered_opt_token_nums_threshold,
                                   num_topk, layered_nvl_peers);
    auto clean_meta_0 = layout.buffers[0].clean_meta();
    auto clean_meta_1 = layout.buffers[1].clean_meta();

    std::pair<int64_t*, int> clean_node_meta_0 = {nullptr, 0};
    std::pair<int64_t*, int> clean_node_meta_1 = {nullptr, 0};
    if (enable_ll_layered_opt) {
        clean_node_meta_0 = layout.buffers[0].clean_node_meta();
        clean_node_meta_1 = layout.buffers[1].clean_node_meta();
    }

    auto check_boundary = [=](void* ptr, size_t num_bytes) {
        auto offset = reinterpret_cast<int64_t>(ptr) - reinterpret_cast<int64_t>(rdma_buffer_ptr);
        EP_HOST_ASSERT(0 <= offset and offset + num_bytes <= num_rdma_bytes);
    };
    check_boundary(clean_meta_0.first, clean_meta_0.second * sizeof(int64_t));
    check_boundary(clean_meta_1.first, clean_meta_1.second * sizeof(int64_t));
    if (enable_ll_layered_opt) {
        check_boundary(clean_node_meta_0.first, clean_node_meta_0.second * sizeof(int64_t));
        check_boundary(clean_node_meta_1.first, clean_node_meta_1.second * sizeof(int64_t));
    }

    internode_ll::clean_low_latency_buffer(clean_meta_0.first, clean_meta_0.second,
                                           clean_meta_1.first, clean_meta_1.second,
                                           get_current_torch_stream(),
                                           clean_node_meta_0.first, clean_node_meta_0.second,
                                           clean_node_meta_1.first, clean_node_meta_1.second);
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>, torch::Tensor, torch::Tensor, std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::optional<torch::Tensor>, torch::Tensor, std::optional<EventHandle>, std::optional<RecvHook>>
Buffer::low_latency_dispatch(const torch::Tensor& x, const torch::Tensor& topk_idx, const torch::Tensor& topk_weights,
                             int num_max_dispatch_tokens_per_rank, int num_experts,
                             int quant_type, int quant_group_size, bool fp8_round_scale,
                             bool async, bool return_recv_hook, const std::optional<torch::Tensor>& x_scales,
                             int low_latency_route_mode) {
    EP_HOST_ASSERT(low_latency_mode);

    // Tensor checks
    // By default using `ptp128c` FP8 cast
    // EP_HOST_ASSERT(x.dim() == 2 and x.is_contiguous() and x.scalar_type() == torch::kBFloat16);
    EP_HOST_ASSERT(x.dim() == 2 and x.is_contiguous());
    EP_HOST_ASSERT(x.scalar_type() == torch::kBFloat16);
    EP_HOST_ASSERT(x.size(1) % sizeof(int4) == 0 and x.size(1) % 128 == 0);
    EP_HOST_ASSERT(topk_idx.dim() == 2 and topk_idx.is_contiguous());
    EP_HOST_ASSERT(x.size(0) == topk_idx.size(0) and x.size(0) <= num_max_dispatch_tokens_per_rank);
    EP_HOST_ASSERT(topk_idx.scalar_type() == torch::kInt64);
    EP_HOST_ASSERT(num_experts % num_ranks == 0);

    auto num_tokens = static_cast<int>(x.size(0)), hidden = static_cast<int>(x.size(1));
    EP_HOST_ASSERT(is_valid_low_latency_route_mode(low_latency_route_mode));
    auto num_topk = static_cast<int>(topk_idx.size(1));
    auto num_local_experts = num_experts / num_ranks;

    auto compute_stream = get_current_torch_stream();
    EP_HOST_ASSERT(not (async and return_recv_hook));

    auto packed_recv_weights_info = std::optional<torch::Tensor>(); // The last line is used to record the meaningful location of local experts.
    auto recv_token_unique_counter = std::optional<torch::Tensor>(); // only one
    auto node_topk_froward_rank_mask = std::optional<torch::Tensor>();
    auto node_tokens = std::optional<torch::Tensor>(); // only one
    auto recv_token_meta = std::optional<torch::Tensor>();

    // Buffer control
    LowLatencyLayout layout(rdma_buffer_ptr, rdma_buffer_ptr_hdp, num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts, quant_group_size, enable_ll_layered_opt, ll_layered_opt_token_nums_threshold, num_topk, layered_nvl_peers);
    EP_HOST_ASSERT(layout.total_bytes <= num_rdma_bytes);
    auto buffer_idx = low_latency_buffer_idx;
    auto buffer = layout.buffers[buffer_idx];
    auto next_buffer = layout.buffers[low_latency_buffer_idx ^= 1];

    auto global_atomic_counter = torch::zeros({1}, torch::dtype(torch::kInt32).device(torch::kCUDA));

    // Wait previous tasks to be finished
    // NOTES: the hook mode will always use the default stream
    auto launch_stream = return_recv_hook ? compute_stream : comm_stream;
    if (not return_recv_hook)
        stream_wait(launch_stream, compute_stream);

    // Allocate packed tensors
    auto packed_recv_x_dtype = torch::kBFloat16;
    switch (quant_type) {
        case 1: packed_recv_x_dtype = torch::kInt8;             break;
        case 2: packed_recv_x_dtype = torch::kFloat8_e4m3fn;    break;
        case 3: packed_recv_x_dtype = torch::kFloat8_e4m3fn;    break;
        case 4: packed_recv_x_dtype = torch::kFloat8_e5m2;      break;
    }
    
    auto packed_recv_x = torch::empty({num_local_experts, num_ranks * num_max_dispatch_tokens_per_rank, hidden}, x.options().dtype(packed_recv_x_dtype));

    torch::Dtype dtype = torch::kInt32;
    if(enable_combine_overlap or (enable_ll_layered_opt && num_tokens >= ll_layered_opt_token_nums_threshold)){
        dtype = torch::kInt64;
    }
    int recv_src_info_line_nums = num_local_experts;
    if (enable_ll_layered_opt && num_tokens >= ll_layered_opt_token_nums_threshold) {
        recv_src_info_line_nums += 1; // use to record expert_mask
    }
    auto packed_recv_src_info = torch::empty(
        {recv_src_info_line_nums, num_ranks * num_max_dispatch_tokens_per_rank},
        torch::dtype(dtype).device(torch::kCUDA)
    );

    auto packed_recv_layout_range = torch::empty({num_local_experts, num_ranks}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto packed_recv_count = torch::empty({num_local_experts}, torch::dtype(torch::kInt32).device(torch::kCUDA));

    float* packed_recv_weights_info_ptr = nullptr;
    auto recv_token_unique_map = std::optional<torch::Tensor>();
    int* recv_token_unique_map_ptr = nullptr;
    int* recv_token_unique_counter_ptr = nullptr;
    int64_t* recv_token_meta_ptr = nullptr;
    void* node_topk_froward_rank_mask_ptr = nullptr;
    int* node_tokens_ptr = nullptr;

    // Allocate column-majored scales
    auto packed_recv_x_scales = std::optional<torch::Tensor>();
    void* packed_recv_x_scales_ptr = nullptr;
    if (quant_type > 0) {
        EP_HOST_ASSERT((num_ranks * num_max_dispatch_tokens_per_rank) % 4 == 0 and "TMA requires the number of tokens to be multiple of 4");
        // TODO: support unaligned cases
        EP_HOST_ASSERT(hidden % (QUANTIZATION_GROUPSIZE * 4) == 0);
        
        int scales_col_size = 1;
        if (quant_group_size > 0) {
            if (quant_type == 3) {
                scales_col_size = hidden / (QUANTIZATION_GROUPSIZE * 4);
            } else {
                scales_col_size = hidden / QUANTIZATION_GROUPSIZE; // 128
            }
        }

        if (quant_type == 3) {
            EP_HOST_ASSERT(fp8_round_scale && quant_group_size == 128);
            packed_recv_x_scales = torch::empty({num_local_experts, scales_col_size, num_ranks * num_max_dispatch_tokens_per_rank},
                                                torch::dtype(torch::kInt).device(torch::kCUDA));
        } else {
            packed_recv_x_scales = torch::empty({num_local_experts, scales_col_size, num_ranks * num_max_dispatch_tokens_per_rank},
                                                torch::dtype(torch::kFloat32).device(torch::kCUDA));
        }
        packed_recv_x_scales = torch::transpose(packed_recv_x_scales.value(), 1, 2);
        packed_recv_x_scales_ptr = packed_recv_x_scales->data_ptr();
    }
    if (enable_ll_layered_opt && num_tokens >= ll_layered_opt_token_nums_threshold) {
        const auto layered_develop_route = resolve_layered_develop_route(
            low_latency_route_mode, layered_develop_runtime_config);
        const bool enable_ll_layered_develop = layered_develop_route.enabled;
        packed_recv_weights_info = torch::empty({recv_src_info_line_nums, num_ranks * num_max_dispatch_tokens_per_rank}, torch::dtype(torch::kFloat).device(torch::kCUDA)); // The last line is used to record the meaningful location of local experts.
        packed_recv_weights_info_ptr = packed_recv_weights_info->data_ptr<float>();
        recv_token_unique_map = torch::empty({num_ranks * num_max_dispatch_tokens_per_rank}, torch::dtype(torch::kInt32).device(torch::kCUDA));
        recv_token_unique_map_ptr = recv_token_unique_map->data_ptr<int>();
        recv_token_unique_counter = torch::empty({1}, torch::dtype(torch::kInt32).device(torch::kCUDA)); // only one
        recv_token_unique_counter_ptr = recv_token_unique_counter->data_ptr<int>();
        recv_token_meta = torch::empty({num_ranks * num_max_dispatch_tokens_per_rank}, torch::dtype(torch::kInt64).device(torch::kCUDA));
        recv_token_meta_ptr = recv_token_meta->data_ptr<int64_t>();
        const int layered_num_nodes = num_ranks / layered_nvl_peers;
        EP_HOST_ASSERT(not enable_ll_layered_develop or layered_nvl_peers == NUM_MAX_NVL_PEERS);
        node_topk_froward_rank_mask = torch::empty({layered_num_nodes * num_max_dispatch_tokens_per_rank},
            torch::dtype(enable_ll_layered_develop ? torch::kUInt32 : torch::kUInt64).device(torch::kCUDA));
        node_topk_froward_rank_mask_ptr = node_topk_froward_rank_mask->data_ptr();
        node_tokens = torch::empty({layered_num_nodes}, torch::dtype(torch::kInt32).device(torch::kCUDA));
        node_tokens_ptr = node_tokens->data_ptr<int>();

        // Kernel launch
        auto next_clean_meta = next_buffer.clean_meta();
        auto next_clean_node_meta = next_buffer.clean_node_meta();
        if (enable_ll_layered_develop) {
            EP_HOST_ASSERT(!return_recv_hook &&
                           "layered_develop dispatch requires return_recv_hook=false");
            internode_ll::dispatch_ll_layered_develop_facade(
                packed_recv_x.data_ptr(), packed_recv_x_scales_ptr,
                packed_recv_src_info.data_ptr<int64_t>(), packed_recv_weights_info_ptr, packed_recv_layout_range.data_ptr<int64_t>(),
                packed_recv_count.data_ptr<int>(),
                global_atomic_counter.data_ptr<int>(),
                recv_token_unique_map_ptr, recv_token_unique_counter_ptr, recv_token_meta_ptr,
                buffer.dispatch_rdma_recv_data_buffer, buffer.dispatch_rdma_recv_count_buffer, buffer.dispatch_rdma_node_recv_flag_buffer,
                buffer.dispatch_rdma_send_buffer,
                x.data_ptr(), topk_idx.data_ptr<int64_t>(), topk_weights.data_ptr<float>(), static_cast<uint32_t*>(node_topk_froward_rank_mask_ptr), node_tokens_ptr,
                next_clean_meta.first, next_clean_meta.second, next_clean_node_meta.first, next_clean_node_meta.second,
                num_tokens, hidden, num_max_dispatch_tokens_per_rank,
                num_topk, num_experts, rank, num_ranks, curr_xdp_reg,
                nvl_buffer_ptrs_gpu, buffer_idx, buffer.signaling_buffer_bytes_aligned,
                buffer.send_buffer_bytes, buffer.send_buffer_stride, buffer.recv_buffer_stride,
                quant_type, quant_group_size, fp8_round_scale,
                workspace, num_device_sms, launch_stream,
                layered_develop_route.backend_route_mode);
            std::optional<EventHandle> event;
            if (async)
                event = EventHandle(launch_stream);
            else
                stream_wait(compute_stream, launch_stream);
            return {packed_recv_x, packed_recv_x_scales, packed_recv_count, packed_recv_src_info, packed_recv_weights_info,
                    recv_token_unique_counter, recv_token_meta, node_topk_froward_rank_mask, node_tokens,
                    packed_recv_layout_range, event, std::nullopt};
        }

        using LayeredDispatchFn = decltype(&internode_ll::dispatch_ll_layered_opt);
        const LayeredDispatchFn layered_dispatch_fn = &internode_ll::dispatch_ll_layered_opt;
        auto launcher = [=](int phases) {
            layered_dispatch_fn(packed_recv_x.data_ptr(), packed_recv_x_scales_ptr,
                                packed_recv_src_info.data_ptr<int64_t>(), packed_recv_weights_info_ptr, packed_recv_layout_range.data_ptr<int64_t>(),
                                packed_recv_count.data_ptr<int>(),
                                global_atomic_counter.data_ptr<int>(),
                                recv_token_unique_map_ptr,      // [num_ranks * num_max_dispatch_tokens_per_rank], init=-1
                                recv_token_unique_counter_ptr,  // [1], init=0，
                                recv_token_meta_ptr,        // [num_ranks * num_max_dispatch_tokens_per_rank]
                                buffer.dispatch_rdma_recv_data_buffer, buffer.dispatch_rdma_recv_count_buffer, buffer.dispatch_rdma_node_recv_flag_buffer,
                                buffer.dispatch_rdma_send_buffer,
                                x.data_ptr(), topk_idx.data_ptr<int64_t>(), topk_weights.data_ptr<float>(), static_cast<uint64_t*>(node_topk_froward_rank_mask_ptr), node_tokens_ptr,
                                next_clean_meta.first, next_clean_meta.second, next_clean_node_meta.first, next_clean_node_meta.second,
                                num_tokens, hidden, num_max_dispatch_tokens_per_rank,
                                num_topk, num_experts, rank, num_ranks, curr_xdp_reg,
                                nvl_buffer_ptrs_gpu, buffer_idx, buffer.signaling_buffer_bytes_aligned,
                                buffer.send_buffer_bytes, buffer.send_buffer_stride, buffer.recv_buffer_stride,
                                quant_type, quant_group_size, fp8_round_scale,
                                workspace, num_device_sms, launch_stream, phases,
                                layered_nvl_peers);
        };
        launcher(return_recv_hook ? LOW_LATENCY_SEND_PHASE : (LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE));

        // Wait streams
        std::optional<EventHandle> event;
        if (async) {
            // NOTES: we must ensure the all tensors will not be deallocated before the stream-wait happens,
            // so in Python API, we must wrap all tensors into the event handle.
            event = EventHandle(launch_stream);
        } else if (not return_recv_hook) {
            stream_wait(compute_stream, launch_stream);
        }

        // Receiver callback
        auto recv_hook = make_recv_hook(return_recv_hook, [=]() { launcher(LOW_LATENCY_RECV_PHASE); });

        // Return values
        return {packed_recv_x, packed_recv_x_scales, packed_recv_count, packed_recv_src_info, packed_recv_weights_info, recv_token_unique_counter, recv_token_meta, node_topk_froward_rank_mask, node_tokens, packed_recv_layout_range, event, recv_hook};
    } else {
        // Kernel launch
        auto next_clean_meta = next_buffer.clean_meta();
        auto launcher = [=](int phases) {
            internode_ll::dispatch(
                packed_recv_x.data_ptr(), packed_recv_x_scales_ptr,
                packed_recv_src_info.data_ptr<int>(), packed_recv_layout_range.data_ptr<int64_t>(),
                packed_recv_count.data_ptr<int>(),
                global_atomic_counter.data_ptr<int>(),
                buffer.dispatch_rdma_recv_data_buffer, buffer.dispatch_rdma_recv_count_buffer,
                buffer.dispatch_rdma_send_buffer,
                x.data_ptr(), topk_idx.data_ptr<int64_t>(),
                next_clean_meta.first, next_clean_meta.second,
                num_tokens, hidden, num_max_dispatch_tokens_per_rank,
                num_topk, num_experts, rank, num_ranks,
                quant_type, quant_group_size, fp8_round_scale,
                workspace, num_device_sms, launch_stream, phases);
        };
        launcher(return_recv_hook ? LOW_LATENCY_SEND_PHASE : (LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE));

        // Wait streams
        std::optional<EventHandle> event;
        if (async) {
            // NOTES: we must ensure the all tensors will not be deallocated before the stream-wait happens,
            // so in Python API, we must wrap all tensors into the event handle.
            event = EventHandle(launch_stream);
        } else if (not return_recv_hook) {
            stream_wait(compute_stream, launch_stream);
        }

        // Receiver callback
        auto recv_hook = make_recv_hook(return_recv_hook, [=]() { launcher(LOW_LATENCY_RECV_PHASE); });

        // Return values
        return {packed_recv_x, packed_recv_x_scales, packed_recv_count, packed_recv_src_info, packed_recv_weights_info, recv_token_unique_counter, recv_token_meta, node_topk_froward_rank_mask, node_tokens, packed_recv_layout_range, event, recv_hook};
    }

}

std::tuple<torch::Tensor, std::optional<EventHandle>, std::optional<RecvHook>>
Buffer::low_latency_combine(const torch::Tensor& x, const torch::Tensor& topk_idx, const torch::Tensor& topk_weights,
                            const torch::Tensor& src_info, const std::optional<torch::Tensor>& weight_info, const std::optional<torch::Tensor>& token_unique_counter, const std::optional<torch::Tensor>& token_meta,
                             const std::optional<torch::Tensor>& node_topk_froward_rank_mask, const std::optional<torch::Tensor>& node_tokens,
                             const torch::Tensor& layout_range,
                            const std::optional<torch::Tensor>& packed_recv_count,
                            const std::optional<torch::Tensor>& comp_signal,
                            int block_m, int threshold, int num_sms,
                            const std::optional<torch::Tensor>& combine_wait_recv_cost_stats,
                            int num_max_dispatch_tokens_per_rank, int num_experts,
                            bool use_logfmt,
                            bool zero_copy, bool async, bool return_recv_hook,
                            const std::optional<torch::Tensor>& out,
                            int low_latency_route_mode) {
    EP_HOST_ASSERT(low_latency_mode);
    EP_HOST_ASSERT(is_valid_low_latency_route_mode(low_latency_route_mode));
    // combine overlap checks
    auto num_combined_tokens = static_cast<int>(topk_weights.size(0));
    EP_HOST_ASSERT((!enable_combine_overlap || return_recv_hook) and "Overlap mode requires return_recv_hook=True");
    EP_HOST_ASSERT((!enable_combine_overlap || packed_recv_count.has_value()) && "Overlap mode requires packed_recv_count has value");
    EP_HOST_ASSERT((!enable_combine_overlap || comp_signal.has_value()) && "Overlap mode requires comp_signal has value");
    EP_HOST_ASSERT((!enable_combine_overlap || block_m != -1) && "Overlap mode requires block_m != -1");
    EP_HOST_ASSERT((!enable_combine_overlap || threshold != -1) && "Overlap mode requires threshold != -1");
    EP_HOST_ASSERT((!enable_combine_overlap || num_sms != -1) && "Overlap mode requires num_sms != -1");
    EP_HOST_ASSERT((!enable_ll_layered_opt || weight_info.has_value()) && "enable_ll_layered_opt mode requires weight_info");
    EP_HOST_ASSERT((!enable_ll_layered_opt || token_unique_counter.has_value()) && "enable_ll_layered_opt mode requires token_unique_counter");
    EP_HOST_ASSERT((!enable_ll_layered_opt || token_meta.has_value()) && "enable_ll_layered_opt mode requires token_meta");
    EP_HOST_ASSERT((!(enable_ll_layered_opt && num_combined_tokens >= ll_layered_opt_token_nums_threshold) || weight_info.has_value()) && "enable_ll_layered_opt mode requires weight_info");
    EP_HOST_ASSERT((!(enable_ll_layered_opt && num_combined_tokens >= ll_layered_opt_token_nums_threshold) || token_unique_counter.has_value()) && "enable_ll_layered_opt mode requires token_unique_counter");
    EP_HOST_ASSERT((!(enable_ll_layered_opt && num_combined_tokens >= ll_layered_opt_token_nums_threshold) || token_meta.has_value()) && "enable_ll_layered_opt mode requires token_meta");
    EP_HOST_ASSERT((!(enable_ll_layered_opt && num_combined_tokens >= ll_layered_opt_token_nums_threshold) || node_topk_froward_rank_mask.has_value()) && "enable_ll_layered_opt mode requires node_topk_froward_rank_mask");
    EP_HOST_ASSERT((!(enable_ll_layered_opt && num_combined_tokens >= ll_layered_opt_token_nums_threshold) || node_tokens.has_value()) && "enable_ll_layered_opt mode requires node_tokens");
    if (comp_signal.has_value()) {
        EP_HOST_ASSERT(comp_signal->dim() == 1 and comp_signal->is_contiguous());
        EP_HOST_ASSERT(comp_signal->scalar_type() == torch::kInt32);
        EP_HOST_ASSERT(comp_signal->size(0) == num_experts / num_ranks * ((num_ranks * num_max_dispatch_tokens_per_rank + 63) / 64));
    }

    // Tensor checks
    EP_HOST_ASSERT(x.dim() == 3 and x.is_contiguous() and x.scalar_type() == torch::kBFloat16);
    EP_HOST_ASSERT(x.size(0) == num_experts / num_ranks);
    EP_HOST_ASSERT(x.size(1) == num_ranks * num_max_dispatch_tokens_per_rank);
    EP_HOST_ASSERT(x.size(2) % sizeof(int4) == 0 and x.size(2) % 128 == 0);
    EP_HOST_ASSERT(topk_idx.dim() == 2 and topk_idx.is_contiguous());
    EP_HOST_ASSERT(topk_idx.size(0) == topk_weights.size(0) and topk_idx.size(1) == topk_weights.size(1));
    EP_HOST_ASSERT(topk_idx.scalar_type() == torch::kInt64);
    EP_HOST_ASSERT(topk_weights.dim() == 2 and topk_weights.is_contiguous());
    EP_HOST_ASSERT(topk_weights.size(0) <= num_max_dispatch_tokens_per_rank);
    EP_HOST_ASSERT(topk_weights.scalar_type() == torch::kFloat32);
    EP_HOST_ASSERT(src_info.dim() == 2 and src_info.is_contiguous());
    if (enable_ll_layered_opt && num_combined_tokens >= ll_layered_opt_token_nums_threshold) {
        EP_HOST_ASSERT(src_info.scalar_type() == torch::kInt64 and (x.size(0) + 1) == src_info.size(0));
    } else if (!enable_combine_overlap) {
        EP_HOST_ASSERT(src_info.scalar_type() == torch::kInt32 and x.size(0) == src_info.size(0));
    } else {
        EP_HOST_ASSERT(src_info.scalar_type() == torch::kInt64 and x.size(0) == src_info.size(0));
    }

    EP_HOST_ASSERT(layout_range.dim() == 2 and layout_range.is_contiguous());
    EP_HOST_ASSERT(layout_range.scalar_type() == torch::kInt64);
    EP_HOST_ASSERT(layout_range.size(0) == num_experts / num_ranks and layout_range.size(1) == num_ranks);

    if (combine_wait_recv_cost_stats.has_value()) {
        EP_HOST_ASSERT(combine_wait_recv_cost_stats->scalar_type() == torch::kInt64);
        EP_HOST_ASSERT(combine_wait_recv_cost_stats->dim() == 1 and combine_wait_recv_cost_stats->is_contiguous());
        EP_HOST_ASSERT(combine_wait_recv_cost_stats->size(0) == num_ranks);
    }

    auto hidden = static_cast<int>(x.size(2));
    auto num_local_experts = num_experts / num_ranks, num_topk = static_cast<int>(topk_weights.size(1));
    auto global_atomic_counter = torch::zeros({1}, torch::dtype(torch::kInt32).device(torch::kCUDA));
    auto atomic_counter_per_node = std::optional<torch::Tensor>();
    int* atomic_counter_per_node_ptr = nullptr;

    // Buffer control
    LowLatencyLayout layout(rdma_buffer_ptr, rdma_buffer_ptr_hdp, num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts, 0, enable_ll_layered_opt, ll_layered_opt_token_nums_threshold, num_topk, layered_nvl_peers);
    EP_HOST_ASSERT(layout.total_bytes <= num_rdma_bytes);
    auto buffer_idx = low_latency_buffer_idx;
    auto buffer = layout.buffers[buffer_idx];
    auto next_buffer = layout.buffers[low_latency_buffer_idx ^= 1];

    // Wait previous tasks to be finished
    // NOTES: the hook mode will always use the default stream
    auto compute_stream = get_current_torch_stream();
    auto launch_stream = return_recv_hook ? compute_stream : comm_stream;
    EP_HOST_ASSERT(not (async and return_recv_hook));
    if (not return_recv_hook)
        stream_wait(launch_stream, compute_stream);

    // Allocate output tensor
    torch::Tensor combined_x;
    if (out.has_value()) {
        EP_HOST_ASSERT(out->dim() == 2 and out->is_contiguous());
        EP_HOST_ASSERT(out->size(0) == num_combined_tokens and out->size(1) == hidden);
        EP_HOST_ASSERT(out->scalar_type() == x.scalar_type());
        combined_x = out.value();
    } else {
        combined_x = torch::empty({num_combined_tokens, hidden}, x.options());
    }

    // Kernel launch
    auto next_clean_meta = next_buffer.clean_meta();
    auto next_clean_node_meta = next_buffer.clean_node_meta();
    if (enable_ll_layered_opt && num_combined_tokens >= ll_layered_opt_token_nums_threshold) {
        atomic_counter_per_node = torch::empty({num_ranks / layered_nvl_peers}, torch::dtype(torch::kInt32).device(torch::kCUDA));
        atomic_counter_per_node_ptr = atomic_counter_per_node->data_ptr<int>();

        const auto layered_develop_route = resolve_layered_develop_route(
            low_latency_route_mode, layered_develop_runtime_config);
        const bool enable_ll_layered_develop = layered_develop_route.enabled;
        EP_HOST_ASSERT(not enable_ll_layered_develop or layered_nvl_peers == NUM_MAX_NVL_PEERS);
        if (enable_ll_layered_develop) {
            EP_HOST_ASSERT(node_topk_froward_rank_mask->scalar_type() == torch::kUInt32);
            EP_HOST_ASSERT(!return_recv_hook &&
                           "layered_develop combine requires return_recv_hook=false");
            internode_ll::combine_ll_layered_develop_facade(
                combined_x.data_ptr(),
                buffer.combine_rdma_recv_data_buffer, buffer.combine_rdma_recv_flag_buffer, buffer.combine_rdma_node_recv_flag_buffer,
                buffer.combine_rdma_send_buffer,
                x.data_ptr(), topk_idx.data_ptr<int64_t>(), topk_weights.data_ptr<float>(), node_topk_froward_rank_mask->data_ptr<uint32_t>(), node_tokens->data_ptr<int>(),
                src_info.data_ptr<int64_t>(), weight_info->data_ptr<float>(), token_unique_counter->data_ptr<int>(), token_meta->data_ptr<int64_t>(), layout_range.data_ptr<int64_t>(),
                global_atomic_counter.data_ptr<int>(), atomic_counter_per_node_ptr,
                next_clean_meta.first, next_clean_meta.second, next_clean_node_meta.first, next_clean_node_meta.second,
                num_combined_tokens, hidden, num_max_dispatch_tokens_per_rank,
                num_topk, num_experts, rank, num_ranks, curr_xdp_reg,
                nvl_buffer_ptrs_gpu, buffer_idx, buffer.signaling_buffer_bytes_aligned,
                buffer.send_buffer_bytes, buffer.send_buffer_stride, buffer.recv_buffer_stride,
                workspace, num_device_sms, num_sms, launch_stream,
                layered_develop_route.backend_route_mode);
            std::optional<EventHandle> event;
            if (async)
                event = EventHandle(launch_stream);
            else
                stream_wait(compute_stream, launch_stream);
            return {combined_x, event, std::nullopt};
        }

        using LayeredCombineFn = decltype(&internode_ll::combine_ll_layered_opt);
        EP_HOST_ASSERT(node_topk_froward_rank_mask->scalar_type() == torch::kUInt64);
        const LayeredCombineFn layered_combine_fn = &internode_ll::combine_ll_layered_opt;

        auto launcher = [=](int phases) {
            layered_combine_fn(combined_x.data_ptr(),
                                  buffer.combine_rdma_recv_data_buffer, buffer.combine_rdma_recv_flag_buffer, buffer.combine_rdma_node_recv_flag_buffer,
                                  buffer.combine_rdma_send_buffer,
                                  x.data_ptr(), topk_idx.data_ptr<int64_t>(), topk_weights.data_ptr<float>(), node_topk_froward_rank_mask->data_ptr<uint64_t>(), node_tokens->data_ptr<int>(),
                                  src_info.data_ptr<int64_t>(), weight_info->data_ptr<float>(), token_unique_counter->data_ptr<int>(), token_meta->data_ptr<int64_t>(), layout_range.data_ptr<int64_t>(),
                                  global_atomic_counter.data_ptr<int>(), atomic_counter_per_node_ptr,
                                  next_clean_meta.first, next_clean_meta.second, next_clean_node_meta.first, next_clean_node_meta.second,
                                  num_combined_tokens, hidden, num_max_dispatch_tokens_per_rank,
                                  num_topk, num_experts, rank, num_ranks, curr_xdp_reg,
                                  nvl_buffer_ptrs_gpu, buffer_idx, buffer.signaling_buffer_bytes_aligned,
                                  buffer.send_buffer_bytes, buffer.send_buffer_stride, buffer.recv_buffer_stride,
                                  workspace, num_device_sms, num_sms, launch_stream,
                                  phases, layered_nvl_peers);
        };
        launcher(return_recv_hook ? LOW_LATENCY_SEND_PHASE : (LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE));

        // Wait streams
        std::optional<EventHandle> event;
        if (async) {
            // NOTES: we must ensure the all tensors will not be deallocated before the stream-wait happens,
            // so in Python API, we must wrap all tensors into the event handle.
            event = EventHandle(launch_stream);
        } else if (not return_recv_hook) {
            stream_wait(compute_stream, launch_stream);
        }

        // Receiver callback
        auto recv_hook = make_recv_hook(return_recv_hook, [=]() { launcher(LOW_LATENCY_RECV_PHASE); });

        // Return values
        return {combined_x, event, recv_hook};

    } else if(!enable_combine_overlap) {
        auto launcher = [=](int phases) {
            internode_ll::combine(
                combined_x.data_ptr(),
                buffer.combine_rdma_recv_data_buffer, buffer.combine_rdma_recv_flag_buffer,
                buffer.combine_rdma_send_buffer,
                x.data_ptr(), topk_idx.data_ptr<int64_t>(), topk_weights.data_ptr<float>(),
                src_info.data_ptr<int>(), layout_range.data_ptr<int64_t>(),
                global_atomic_counter.data_ptr<int>(),
                combine_wait_recv_cost_stats.has_value() ? combine_wait_recv_cost_stats->data_ptr<int64_t>() : nullptr,
                next_clean_meta.first, next_clean_meta.second,
                num_combined_tokens, hidden, num_max_dispatch_tokens_per_rank,
                num_topk, num_experts, rank, num_ranks,
                use_logfmt,
                workspace, num_device_sms, launch_stream,
                phases, zero_copy);
        };
        launcher(return_recv_hook ? LOW_LATENCY_SEND_PHASE : (LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE));

        // Wait streams
        std::optional<EventHandle> event;
        if (async) {
            // NOTES: we must ensure the all tensors will not be deallocated before the stream-wait happens,
            // so in Python API, we must wrap all tensors into the event handle.
            event = EventHandle(launch_stream);
        } else if (not return_recv_hook) {
            stream_wait(compute_stream, launch_stream);
        }

        // Receiver callback
        auto recv_hook = make_recv_hook(return_recv_hook, [=]() { launcher(LOW_LATENCY_RECV_PHASE); });

        // Return values
        return {combined_x, event, recv_hook};
    } else {
        auto launcher = [=](int phases) {
            internode_ll::combine_sbo(
                combined_x.data_ptr(),
                buffer.combine_rdma_recv_data_buffer, 
                buffer.combine_rdma_recv_flag_buffer,
                buffer.combine_rdma_send_buffer,
                x.data_ptr(), topk_idx.data_ptr<int64_t>(), topk_weights.data_ptr<float>(),
                src_info.data_ptr<int64_t>(), layout_range.data_ptr<int64_t>(),
                true,
                packed_recv_count.has_value() ? packed_recv_count->data_ptr<int>() : nullptr,
                comp_signal.has_value() ? comp_signal->data_ptr<int>() : nullptr,
                block_m, threshold, num_sms,
                global_atomic_counter.data_ptr<int>(),
                combine_wait_recv_cost_stats.has_value() ? combine_wait_recv_cost_stats->data_ptr<int64_t>() : nullptr,
                next_clean_meta.first, next_clean_meta.second,
                num_combined_tokens, hidden, num_max_dispatch_tokens_per_rank,
                num_topk, num_experts, rank, num_ranks,
                workspace, num_device_sms, launch_stream,
                phases, zero_copy);
        };

        launcher(return_recv_hook ? LOW_LATENCY_SEND_PHASE : (LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE));

        // Wait streams
        std::optional<EventHandle> event;
        if (async) {
            // NOTES: we must ensure the all tensors will not be deallocated before the stream-wait happens,
            // so in Python API, we must wrap all tensors into the event handle.
            event = EventHandle(launch_stream);
        } else if (not return_recv_hook) {
            stream_wait(compute_stream, launch_stream);
        }

        // Receiver callback
        auto recv_hook = make_recv_hook(return_recv_hook, [=]() { launcher(LOW_LATENCY_RECV_PHASE); });

        // Return values
        return {combined_x, event, recv_hook};        
    }
}

torch::Tensor Buffer::get_next_low_latency_combine_buffer(int num_max_dispatch_tokens_per_rank, int hidden, int num_experts) {

    LowLatencyLayout layout(rdma_buffer_ptr, rdma_buffer_ptr_hdp, num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts,
                            0, enable_ll_layered_opt, ll_layered_opt_token_nums_threshold, 8,
                            layered_nvl_peers);
    auto buffer = layout.buffers[low_latency_buffer_idx];
    auto dtype = torch::kBFloat16;
    auto num_msg_elems = static_cast<int>(buffer.num_bytes_per_combine_msg / elementSize(torch::kBFloat16));

    EP_HOST_ASSERT(buffer.num_bytes_per_combine_msg % elementSize(torch::kBFloat16) == 0);
    return torch::from_blob(buffer.combine_rdma_send_buffer_data_start,
                            {num_experts / num_ranks, num_ranks * num_max_dispatch_tokens_per_rank, hidden},
                            {num_ranks * num_max_dispatch_tokens_per_rank * num_msg_elems, num_msg_elems, 1},
                            torch::TensorOptions().dtype(dtype).device(torch::kCUDA));
}

#endif

} // namespace deep_ep

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "DeepEP: an efficient expert-parallel communication library";

    pybind11::class_<deep_ep::RecvHook>(m, "_RecvHook")
        .def("__call__", &deep_ep::RecvHook::operator());

    pybind11::class_<deep_ep::Config>(m, "Config")
        .def(pybind11::init<int, int, int, int, int>(),
             py::arg("num_sms") = 20,
             py::arg("num_max_nvl_chunked_send_tokens") = 6, py::arg("num_max_nvl_chunked_recv_tokens") = 256,
             py::arg("num_max_rdma_chunked_send_tokens") = 6, py::arg("num_max_rdma_chunked_recv_tokens") = 256)
        .def("get_nvl_buffer_size_hint", &deep_ep::Config::get_nvl_buffer_size_hint,
             py::arg("hidden_bytes"), py::arg("num_ranks"),
             py::arg("normal_mnnvl") = false)
        .def("get_rdma_buffer_size_hint", &deep_ep::Config::get_rdma_buffer_size_hint);
    m.def("get_low_latency_rdma_size_hint", &deep_ep::get_low_latency_rdma_size_hint);

    pybind11::class_<deep_ep::EventHandle>(m, "EventHandle")
        .def(pybind11::init<>())
        .def("current_stream_wait", &deep_ep::EventHandle::current_stream_wait);

    pybind11::class_<deep_ep::Buffer>(m, "Buffer")
        .def(pybind11::init<int, int, int64_t, int64_t, bool, bool, bool, bool, bool, bool, int, bool>())
        .def("is_available", &deep_ep::Buffer::is_available)
        .def("get_num_rdma_ranks", &deep_ep::Buffer::get_num_rdma_ranks)
        .def("get_rdma_rank", &deep_ep::Buffer::get_rdma_rank)
        .def("get_root_rdma_rank", &deep_ep::Buffer::get_root_rdma_rank)
        .def("get_local_device_id", &deep_ep::Buffer::get_local_device_id)
        .def("get_local_ipc_handle", &deep_ep::Buffer::get_local_ipc_handle)
        .def("get_local_dushmem_unique_id", &deep_ep::Buffer::get_local_dushmem_unique_id)
        .def("get_local_buffer_tensor", &deep_ep::Buffer::get_local_buffer_tensor)
        .def("get_comm_stream", &deep_ep::Buffer::get_comm_stream)
#ifndef DISABLE_ROCSHMEM
        .def("measure_low_latency_data_plane",
             &deep_ep::Buffer::measure_low_latency_data_plane)
        .def("measure_low_latency_plan", &deep_ep::Buffer::measure_low_latency_plan)
#endif
        .def("sync", &deep_ep::Buffer::sync)
        .def("destroy", &deep_ep::Buffer::destroy)
        .def("get_dispatch_layout", &deep_ep::Buffer::get_dispatch_layout,
             py::arg("topk_idx"), py::arg("num_experts"), py::arg("previous_event"), py::arg("async_finish"),
             py::arg("allocate_on_comm_stream"), py::arg("use_layout_opt") = true)
        .def("get_dispatch_layout_out", &deep_ep::Buffer::get_dispatch_layout_out,
             py::arg("topk_idx"), py::arg("num_experts"), py::arg("per_rank"), py::arg("per_rdma"),
             py::arg("per_expert"), py::arg("in_rank"), py::arg("use_layout_opt") = true)
        .def("intranode_dispatch", &deep_ep::Buffer::intranode_dispatch)
        .def("intranode_combine", &deep_ep::Buffer::intranode_combine)
        .def("internode_dispatch", &deep_ep::Buffer::internode_dispatch)
        .def("internode_combine", &deep_ep::Buffer::internode_combine)
#ifndef DISABLE_ROCSHMEM
        .def("clean_low_latency_buffer", &deep_ep::Buffer::clean_low_latency_buffer)
        .def("low_latency_dispatch", &deep_ep::Buffer::low_latency_dispatch)
        .def("low_latency_combine", &deep_ep::Buffer::low_latency_combine)
        .def("get_next_low_latency_combine_buffer", &deep_ep::Buffer::get_next_low_latency_combine_buffer)
#endif
        ;

    // m.def("is_sm90_compiled", deep_ep::is_sm90_compiled);
    // m.attr("int64_t") = py::cast(c10::CppTypeToScalarType<deep_ep::int64_t>::value);
}
