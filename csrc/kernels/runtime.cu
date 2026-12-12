// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "hip/hip_runtime.h"
#include <algorithm>
#include <cstring>
#include <utility>

#include "configs.cuh"
#include "exception.cuh"
#include "launch.cuh"
#include "utils.cuh"
#include "shmem_wrapper.cuh"
#include "rdma_bytes.hpp"

namespace deep_ep {

__device__ int deepep_store_only_barrier = 0;

namespace intranode {

void set_store_only_barrier(bool enable) {
    const int value = enable ? 1 : 0;
    CUDA_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(deepep_store_only_barrier), &value, sizeof(value)));
}

template <int kNumRanks>
__global__ void barrier(int **barrier_signal_ptrs, int rank) {
    barrier_block<kNumRanks>(barrier_signal_ptrs, rank);
}

void barrier(int **barrier_signal_ptrs, int rank, int num_ranks, hipStream_t stream) {
#define BARRIER_LAUNCH_CASE(ranks)                                                                 \
    LAUNCH_KERNEL(&cfg, barrier<ranks>, barrier_signal_ptrs, rank);                                \
    break

    SETUP_LAUNCH_CONFIG(1, kWarpSize, stream);
    SWITCH_RANKS(BARRIER_LAUNCH_CASE);
#undef BARRIER_LAUNCH_CASE
}

} // namespace intranode

namespace internode {

#ifndef DISABLE_ROCSHMEM
shmem_team_t        cpu_rdma_team = EP_SHMEM_TEAM_INVALID;
shmem_team_config_t cpu_rdma_team_config;

std::vector<uint8_t> get_unique_id() {
    shmemx_uniqueid_t unique_id;
    shmemx_get_uniqueid(&unique_id);
    std::vector<uint8_t> result(sizeof(shmemx_uniqueid_t));
    std::memcpy(result.data(), &unique_id, sizeof(shmemx_uniqueid_t));
    return result;
}

int init(const std::vector<uint8_t> &root_unique_id_val, int rank, int num_ranks,
         bool low_latency_mode, int low_latency_nvl_peers) {
    shmemx_uniqueid_t  root_unique_id;
    shmemx_init_attr_t attr;
    std::memcpy(&root_unique_id, root_unique_id_val.data(), sizeof(shmemx_uniqueid_t));
    shmemx_set_attr_uniqueid_args(rank, num_ranks, &root_unique_id, &attr);
    shmemx_init_attr(EP_SHMEMX_INIT_WITH_UNIQUEID, &attr);

    // Create sub-RDMA teams
    // NOTES: if `num_ranks <= NUM_MAX_NVL_PEERS` then only low-latency kernels are used
    const int nvl_peer_width = low_latency_mode ? low_latency_nvl_peers : NUM_MAX_NVL_PEERS;
    EP_HOST_ASSERT(nvl_peer_width > 0 and nvl_peer_width <= NUM_MAX_MNNVL_PEERS);
    if (low_latency_mode and num_ranks > nvl_peer_width) {
        shmem_barrier_all();
        EP_HOST_ASSERT(cpu_rdma_team == EP_SHMEM_TEAM_INVALID);
        EP_HOST_ASSERT(num_ranks % nvl_peer_width == 0);
        EP_HOST_ASSERT(shmem_team_split_strided(
                               EP_SHMEM_TEAM_WORLD, rank % nvl_peer_width,
                               nvl_peer_width, num_ranks / nvl_peer_width,
                               &cpu_rdma_team_config, 0, &cpu_rdma_team) == 0);
        EP_HOST_ASSERT(cpu_rdma_team != EP_SHMEM_TEAM_INVALID);

#ifdef FORCE_DUSHMEM_API
        dushmemi_device_host_state_t* dev_state_ptr = nullptr;
        CUDA_CHECK(hipGetSymbolAddress(reinterpret_cast<void**>(&dev_state_ptr), dushmemi_device_state_d));
        bool ibgda_is_initialized = false;
        CUDA_CHECK(hipMemcpy(&dev_state_ptr->ibgda_is_initialized, &ibgda_is_initialized, sizeof(bool), hipMemcpyHostToDevice));
#endif
    }

    shmem_barrier_all();
    return shmem_my_pe();
}

std::pair<void*, void*> alloc(const RDMABytes &bytes, size_t alignment) {
#ifndef FORCE_DUSHMEM_API
    const auto xdp_bytes = ALIGN(static_cast<size_t>(bytes.recv), alignment);
    const auto hdp_bytes = ALIGN(static_cast<size_t>(bytes.send), alignment);
    return rocshmem::rocshmem_malloc(xdp_bytes, hdp_bytes);
#else
    void *ptr = shmem_align(alignment, std::max(bytes.send, bytes.recv));
    return {ptr, nullptr};
#endif
}

void *ptr(const void *dest, int pe) {
    return shmem_ptr(dest, pe);
}

void *ptr_hdp(const void *dest, int pe) {
    return shmem_ptr_hdp(dest, pe);
}

void free(void *ptr_xdp, void *ptr_hdp) {
#ifndef FORCE_DUSHMEM_API
    shmem_free(ptr_xdp, ptr_hdp);
#else
    shmem_free(ptr_xdp);
#endif
}

void barrier() {
    shmem_barrier_all();
}

bool has_rdma_atomic() {
    return shmem_has_rdma_atomic();
}

void finalize() {
    if (cpu_rdma_team != EP_SHMEM_TEAM_INVALID) {
        shmem_team_destroy(cpu_rdma_team);
        cpu_rdma_team = EP_SHMEM_TEAM_INVALID;
    }
    shmem_finalize();
}
#endif

} // namespace internode

} // namespace deep_ep
