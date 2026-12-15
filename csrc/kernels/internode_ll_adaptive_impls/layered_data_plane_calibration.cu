// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "internode_ll_adaptive_common.cuh"

#include <algorithm>
#include <cmath>
#include <vector>

namespace deep_ep {
namespace internode_ll {
namespace layered_adaptive_detail {

constexpr size_t kCalibrationSmallBytes = 256;
constexpr size_t kCalibrationLargeBytes = 1 << 20;
constexpr int kCalibrationWarmups = 3;
constexpr int kCalibrationRepeats = 7;

__global__ __launch_bounds__(kWarpSize, 1) void
layered_data_plane_round(
        void* recv_payload, void* send_payload, long* recv_flag,
        int* timeout_status, size_t payload_bytes, int rank, int num_ranks) {
    const int lane_id = get_lane_id();
    const int num_nodes = num_ranks / NUM_MAX_NVL_PEERS;
    const int local_rank = rank % NUM_MAX_NVL_PEERS;
    const int local_node = rank / NUM_MAX_NVL_PEERS;
    const int dst_node = (local_node + 1) % num_nodes;
    const int dst_rank = dst_node * NUM_MAX_NVL_PEERS + local_rank;

    if (payload_bytes != 0) {
        internode_ll_putmem_nbi(
            recv_payload, send_payload, num_ranks, dst_rank, dst_node,
            static_cast<int>(payload_bytes));
    }
    syncwarp();
    if (lane_id == 0) {
        internode_ll_long_atomic_add_thread(
            recv_flag, 1, num_ranks, dst_rank, dst_node);
        const auto begin = wall_clock64();
        while (ld_volatile_global(recv_flag) == 0) {
            if (wall_clock64() - begin > NUM_TIMEOUT_CYCLES) {
                *timeout_status = 1;
                break;
            }
            __builtin_amdgcn_s_sleep(NUM_WAIT_CYCLES_TIMES_64);
        }
    }
}

float median(std::vector<float> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

float median_absolute_deviation(
        const std::vector<float>& values, float center) {
    std::vector<float> deviations;
    deviations.reserve(values.size());
    for (const auto value : values)
        deviations.push_back(std::fabs(value - center));
    return median(std::move(deviations));
}

std::vector<float> measure_rounds(
        void* recv_payload, void* send_payload, long* recv_flag,
        int* timeout_status, size_t payload_bytes, int rank, int num_ranks,
        hipStream_t stream, bool* valid) {
    std::vector<float> samples;
    samples.reserve(kCalibrationRepeats);
    hipEvent_t begin = nullptr;
    hipEvent_t end = nullptr;
    CUDA_CHECK(hipEventCreate(&begin));
    CUDA_CHECK(hipEventCreate(&end));
    for (int iteration = 0;
         iteration < kCalibrationWarmups + kCalibrationRepeats; ++iteration) {
        CUDA_CHECK(hipMemsetAsync(recv_flag, 0, sizeof(long), stream));
        CUDA_CHECK(hipMemsetAsync(timeout_status, 0, sizeof(int), stream));
        CUDA_CHECK(hipStreamSynchronize(stream));
        internode::barrier();
        CUDA_CHECK(hipEventRecord(begin, stream));
        SETUP_LAUNCH_CONFIG(1, kWarpSize, stream);
        LAUNCH_KERNEL_NON_COOPERATIVE(
            &cfg, layered_data_plane_round, recv_payload, send_payload,
            recv_flag, timeout_status, payload_bytes, rank, num_ranks);
        CUDA_CHECK(hipEventRecord(end, stream));
        CUDA_CHECK(hipEventSynchronize(end));
        float elapsed_ms = 0.0f;
        CUDA_CHECK(hipEventElapsedTime(&elapsed_ms, begin, end));
        int timed_out = 0;
        CUDA_CHECK(hipMemcpy(
            &timed_out, timeout_status, sizeof(int), hipMemcpyDeviceToHost));
        internode::barrier();
        if (timed_out != 0) {
            *valid = false;
            break;
        }
        if (iteration >= kCalibrationWarmups)
            samples.push_back(elapsed_ms * 1000.0f);
    }
    CUDA_CHECK(hipEventDestroy(begin));
    CUDA_CHECK(hipEventDestroy(end));
    return samples;
}

} // namespace layered_adaptive_detail

LayeredDataPlaneCalibrationResult measure_layered_data_plane(
        void* rdma_buffer, void* rdma_buffer_hdp, size_t num_rdma_bytes,
        void* workspace, int rank, int num_ranks, hipStream_t stream) {
    LayeredDataPlaneCalibrationResult result{};
    if (num_ranks <= NUM_MAX_NVL_PEERS ||
            num_ranks % NUM_MAX_NVL_PEERS != 0)
        return result;

    constexpr size_t kFlagOffset =
        ((layered_adaptive_detail::kCalibrationLargeBytes + 255) / 256) * 256;
    constexpr size_t kRequiredBytes = kFlagOffset + sizeof(long);
    if (num_rdma_bytes < kRequiredBytes)
        return result;

    auto recv_payload = rdma_buffer;
    auto send_payload = rdma_buffer_hdp;
    auto recv_flag = reinterpret_cast<long*>(
        static_cast<uint8_t*>(rdma_buffer) + kFlagOffset);
    auto timeout_status = reinterpret_cast<int*>(workspace);
    CUDA_CHECK(hipMemsetAsync(
        send_payload, 0x5a,
        layered_adaptive_detail::kCalibrationLargeBytes, stream));
    CUDA_CHECK(hipStreamSynchronize(stream));

    bool valid = true;
    const auto notify_samples = layered_adaptive_detail::measure_rounds(
        recv_payload, send_payload, recv_flag, timeout_status, 0, rank,
        num_ranks, stream, &valid);
    const auto small_samples = layered_adaptive_detail::measure_rounds(
        recv_payload, send_payload, recv_flag, timeout_status,
        layered_adaptive_detail::kCalibrationSmallBytes, rank, num_ranks,
        stream, &valid);
    const auto large_samples = layered_adaptive_detail::measure_rounds(
        recv_payload, send_payload, recv_flag, timeout_status,
        layered_adaptive_detail::kCalibrationLargeBytes, rank, num_ranks,
        stream, &valid);
    if (!valid || notify_samples.empty() || small_samples.empty() ||
            large_samples.empty())
        return result;

    const float notify_us =
        layered_adaptive_detail::median(notify_samples);
    const float small_us =
        layered_adaptive_detail::median(small_samples);
    const float large_us =
        layered_adaptive_detail::median(large_samples);
    const float delta_us = large_us - small_us;
    if (!(delta_us > 0.0f))
        return result;
    const float bandwidth_gbps =
        static_cast<float>(
            layered_adaptive_detail::kCalibrationLargeBytes -
            layered_adaptive_detail::kCalibrationSmallBytes) /
        (delta_us * 1000.0f);
    if (!(bandwidth_gbps > 0.0f) || !std::isfinite(bandwidth_gbps))
        return result;
    const float transfer_fixed_us = std::max(
        0.0f, small_us -
            static_cast<float>(
                layered_adaptive_detail::kCalibrationSmallBytes) /
                (bandwidth_gbps * 1000.0f));
    const float uncertainty_us = std::max({
        layered_adaptive_detail::median_absolute_deviation(
            notify_samples, notify_us),
        layered_adaptive_detail::median_absolute_deviation(
            small_samples, small_us),
        layered_adaptive_detail::median_absolute_deviation(
            large_samples, large_us),
        0.1f,
    });
    result.valid = true;
    result.notify_us = notify_us;
    result.transfer_fixed_us = transfer_fixed_us;
    result.transfer_gbps = bandwidth_gbps;
    result.uncertainty_us = uncertainty_us;
    result.small_us = small_us;
    result.large_us = large_us;
    return result;
}

} // namespace internode_ll
} // namespace deep_ep
