// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp8.h>
#include <hip/hip_runtime.h>

#define NUM_MAX_NVL_PEERS 8
#define NUM_MAX_MNNVL_PEERS 40
#define NUM_MAX_RDMA_PEERS 20
#define NUM_MAX_NODES 8
#define NUM_MAX_FIFO_SLOTS 32768
#define NUM_WORKSPACE_BYTES (32 * 1024 * 1024)
#define NUM_MAX_LOCAL_EXPERTS 1024
// notify_dispatch stashes one aligned count per local expert in static shared memory to seed the
// fused scatter's counters, so its shared array is sized by this cap (4 KB at 1024 experts).
#define NUM_MAX_LOCAL_EXPERTS_FOR_SCATTER NUM_MAX_LOCAL_EXPERTS
#define NUM_BUFFER_ALIGNMENT_BYTES 128

#define FINISHED_SUM_TAG 1024

#define NUM_CPU_TIMEOUT_SECS 1000
#define NUM_TIMEOUT_CYCLES 6000000000000ll // 200G cycles ~= 100s

#define NUM_WAIT_NANOSECONDS 500

#define NUM_WAIT_CYCLES_TIMES_64 16

#define LOW_LATENCY_SEND_PHASE 1
#define LOW_LATENCY_RECV_PHASE 2
#define NUM_INTERNODE_DISPATCH_BLOCKS_PER_CHANNEL 3
#define QUANTIZATION_GROUPSIZE 128


static constexpr int32_t kWarpSize = 64;
// For ROCm equals to half the wave size or Nvidia warp size
static constexpr int32_t  kEmulatedWarpSize = kWarpSize / 2;
static constexpr uint64_t kFullWarpMask     = 0xffffffffffffffff;
static constexpr uint64_t kFirstHalfMask    = 0x00000000ffffffff;
static constexpr uint64_t kSecondHalfMask   = 0xffffffff00000000;

// Shared metadata ABI for the isolated adaptive low-latency backend.
using LowLatencyExpertMask = unsigned long long;
static_assert(sizeof(LowLatencyExpertMask) == sizeof(int64_t),
              "low-latency expert mask must occupy one int64 metadata slot");

// combine-gather loop shape: K concurrent k-rows, T int4 columns per lane; (1, 2) measured best.
static constexpr int kCombineGatherK = 1;
static constexpr int kCombineGatherT = 2;

template <typename T> constexpr inline __host__ __device__ T DIVUP(const T &x, const T &y) {
    return (((x) + ((y) -1)) / (y));
}

template <typename T> inline __host__ __device__ T ALIGN(T a, T b) {
    return DIVUP<T>(a, b) * b;
}


// Remove Torch restrictions
#ifdef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#endif
#ifdef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_OPERATORS__
#endif
#ifdef __CUDA_NO_HALF2_OPERATORS__
#undef __CUDA_NO_HALF2_OPERATORS__
#endif
#ifdef __CUDA_NO_BFLOAT16_CONVERSIONS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#endif
#ifdef __CUDA_NO_BFLOAT162_OPERATORS__
#undef __CUDA_NO_BFLOAT162_OPERATORS__
#endif

// Remove Torch restrictions for HIP
#ifdef __HIP_NO_HALF_OPERATORS__
#undef __HIP_NO_HALF_OPERATORS__
#endif

static inline int get_num_cpu_timeout_secs() {
    static int timeout = []() {
        const char *env = std::getenv("DEEPEP_CPU_TIMEOUT_SECS");
        if (!env || env[0] == '\0') {
            return NUM_CPU_TIMEOUT_SECS;
        }
        try {
            return std::stoi(env);
        } catch (...) {
            return NUM_CPU_TIMEOUT_SECS;
        }
    }();
    return timeout;
}
