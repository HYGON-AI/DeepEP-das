// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <cstdlib>
#include <cmath>

namespace deep_ep {
namespace internode_ll {
namespace layered_adaptive_detail {

struct LayeredPeerCostModel {
    float plan_launch_us = 0.0f;
    float pack_gbps = 0.0f;
    float scatter_gbps = 0.0f;
    float rdma_fixed_us = 0.0f;
    float rdma_gbps = 0.0f;
    float notify_us = 0.0f;
    float uncertainty_us = 0.0f;
    uint32_t valid = 0;
};

constexpr uint32_t kDefaultMinDevelopAdmissionTokens = 10;

inline float layered_peer_env_float(const char* name, float fallback = 0.0f) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0')
        return fallback;
    char* end = nullptr;
    const float parsed = std::strtof(value, &end);
    if (end == value || *end != '\0')
        return fallback;
    return parsed;
}

inline uint32_t layered_peer_min_develop_admission_tokens() {
    // Parse once during the first Develop call. The threshold is a cheap
    // admission guard; hardware and shape costs still decide whether Compact
    // is profitable after the guard passes.
    static const uint32_t threshold = []() {
        const char* value =
            std::getenv("DEEPEP_LL_LAYERED_DEVELOP_MIN_TOKENS");
        if (value == nullptr || *value == '\0')
            return kDefaultMinDevelopAdmissionTokens;

        char* end = nullptr;
        const unsigned long parsed = std::strtoul(value, &end, 10);
        if (end == value || *end != '\0' ||
                parsed > static_cast<unsigned long>(~uint32_t{0}))
            return kDefaultMinDevelopAdmissionTokens;
        return static_cast<uint32_t>(parsed);
    }();
    return threshold;
}

inline LayeredPeerCostModel load_layered_peer_cost_model() {
    LayeredPeerCostModel model{};
    model.valid = static_cast<uint32_t>(
        layered_peer_env_float("DEEPEP_CALIBRATION_VALID") != 0.0f);
    model.plan_launch_us = layered_peer_env_float(
        "DEEPEP_CALIBRATION_PLAN_LAUNCH_US");
    model.pack_gbps = layered_peer_env_float(
        "DEEPEP_CALIBRATION_PACK_GBPS");
    model.scatter_gbps = layered_peer_env_float(
        "DEEPEP_CALIBRATION_SCATTER_GBPS");
    model.rdma_fixed_us = layered_peer_env_float(
        "DEEPEP_CALIBRATION_RDMA_FIXED_US");
    model.rdma_gbps = layered_peer_env_float(
        "DEEPEP_CALIBRATION_RDMA_GBPS");
    model.notify_us = layered_peer_env_float(
        "DEEPEP_CALIBRATION_NOTIFY_US");
    model.uncertainty_us = layered_peer_env_float(
        "DEEPEP_CALIBRATION_UNCERTAINTY_US");
    if (model.pack_gbps <= 0.0f || model.scatter_gbps <= 0.0f ||
            model.rdma_gbps <= 0.0f ||
            !std::isfinite(model.pack_gbps) ||
            !std::isfinite(model.scatter_gbps) ||
            !std::isfinite(model.rdma_gbps) ||
            !std::isfinite(model.plan_launch_us) ||
            !std::isfinite(model.uncertainty_us) ||
            !std::isfinite(model.rdma_fixed_us) ||
            !std::isfinite(model.notify_us) ||
            model.plan_launch_us < 0.0f || model.uncertainty_us < 0.0f)
        model.valid = 0;
    return model;
}

inline const LayeredPeerCostModel& cached_layered_peer_cost_model() {
    static const LayeredPeerCostModel model = load_layered_peer_cost_model();
    return model;
}

__host__ __device__ __forceinline__ bool layered_peer_compact_is_cheaper(
        const LayeredPeerCostModel& model, uint32_t dense_records,
        uint32_t compact_records, uint32_t record_bytes,
        float plan_cost_us) {
    // A zero-record Compact peer still participates in the generation/ready
    // protocol. Until zero-payload notification has an independently proven
    // lifecycle, keep it Dense. One-record spans cannot amortize plan/pack and
    // were the exact Token=1 peer_r33 deadlock boundary.
    if (!model.valid || dense_records <= 1 || compact_records == 0 ||
            compact_records >= dense_records)
        return false;
    const float dense_bytes = static_cast<float>(dense_records) * record_bytes;
    const float compact_bytes = static_cast<float>(compact_records) * record_bytes;
    const float dense_us = model.rdma_fixed_us + model.notify_us +
        dense_bytes / (model.rdma_gbps * 1000.0f);
    const float compact_us = plan_cost_us + model.rdma_fixed_us +
        model.notify_us + model.uncertainty_us +
        compact_bytes / (model.rdma_gbps * 1000.0f) +
        compact_bytes / (model.pack_gbps * 1000.0f) +
        compact_bytes / (model.scatter_gbps * 1000.0f);
    // compact_us already contains uncertainty_us.  Keep a separate launch
    // margin without charging calibration uncertainty twice.
    const float safety_margin_us = plan_cost_us * 0.10f;
    return compact_us + safety_margin_us < dense_us;
}

inline uint32_t layered_peer_compact_record_limit(
        const LayeredPeerCostModel& model, uint32_t dense_records,
        uint32_t record_bytes, bool separate_plan_launch) {
    if (!model.valid || dense_records <= 1 ||
            dense_records < layered_peer_min_develop_admission_tokens())
        return 0;
    const float plan_cost_us =
        separate_plan_launch ? model.plan_launch_us : 0.0f;
    uint32_t first = 1;
    uint32_t last = dense_records - 1;
    uint32_t result = 0;
    while (first <= last) {
        const uint32_t middle = first + (last - first) / 2;
        if (layered_peer_compact_is_cheaper(
                model, dense_records, middle, record_bytes,
                plan_cost_us)) {
            result = middle;
            first = middle + 1;
        } else {
            last = middle - 1;
        }
    }
    return result;
}

// Dispatch owns one Plan launch for the whole call, whereas the generic
// helper above is intentionally conservative for an independently selected
// peer.  Do not charge the same launch to every remote peer here.  The
// calibration MAD is confidence information, not a protocol operation, so it
// must not be modeled as a per-peer latency either.
inline bool layered_dispatch_peer_compact_is_cheaper(
        const LayeredPeerCostModel& model, uint32_t dense_records,
        uint32_t compact_records, uint32_t record_bytes,
        uint32_t remote_peer_count, bool separate_plan_launch) {
    if (!model.valid || dense_records <= 1 || compact_records == 0 ||
            compact_records >= dense_records || remote_peer_count == 0)
        return false;

    const float amortized_plan_us = separate_plan_launch
        ? model.plan_launch_us / static_cast<float>(remote_peer_count)
        : 0.0f;
    const float safety_margin_us = amortized_plan_us * 0.10f;
    const float dense_payload_us =
        static_cast<float>(dense_records) * record_bytes /
        (model.rdma_gbps * 1000.0f);
    const float compact_payload_us =
        static_cast<float>(compact_records) * record_bytes /
            (model.rdma_gbps * 1000.0f) +
        static_cast<float>(compact_records) * record_bytes /
            (model.pack_gbps * 1000.0f) +
        static_cast<float>(compact_records) * record_bytes /
            (model.scatter_gbps * 1000.0f);
    return compact_payload_us + amortized_plan_us + safety_margin_us <
        dense_payload_us;
}

inline uint32_t layered_dispatch_compact_record_limit(
        const LayeredPeerCostModel& model, uint32_t dense_records,
        uint32_t record_bytes, uint32_t remote_peer_count,
        bool separate_plan_launch) {
    if (!model.valid || dense_records <= 1 || remote_peer_count == 0 ||
            dense_records < layered_peer_min_develop_admission_tokens())
        return 0;

    uint32_t first = 1;
    uint32_t last = dense_records - 1;
    uint32_t result = 0;
    while (first <= last) {
        const uint32_t middle = first + (last - first) / 2;
        if (layered_dispatch_peer_compact_is_cheaper(
                model, dense_records, middle, record_bytes,
                remote_peer_count, separate_plan_launch)) {
            result = middle;
            first = middle + 1;
        } else {
            last = middle - 1;
        }
    }
    return result;
}

} // namespace layered_adaptive_detail
} // namespace internode_ll
} // namespace deep_ep
