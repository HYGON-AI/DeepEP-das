// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

namespace deep_ep::internode_ll::layered_adaptive_detail {

struct LayeredTransferShape {
    uint32_t hidden;
    uint32_t topk;
    uint32_t quant_type;
    uint32_t quant_group_size;
};

__host__ __device__ __forceinline__ uint64_t layered_dispatch_encoded_bytes(
        const LayeredTransferShape& shape) {
    if (shape.quant_type == 0)
        return static_cast<uint64_t>(shape.hidden) * 2;
    if (shape.quant_type == 1 || shape.quant_type == 2) {
        const uint64_t scales = shape.quant_group_size == 0
            ? 4
            : (shape.hidden + shape.quant_group_size - 1) /
                shape.quant_group_size;
        return static_cast<uint64_t>(shape.hidden) + scales * sizeof(float);
    }
    if (shape.quant_type == 3) {
        const uint64_t scales = (shape.hidden + 511) / 512;
        return static_cast<uint64_t>(shape.hidden) / 2 +
            scales * sizeof(uint32_t);
    }
    return static_cast<uint64_t>(shape.hidden) * 2;
}

__host__ __device__ __forceinline__ uint64_t layered_dispatch_record_bytes(
        const LayeredTransferShape& shape) {
    return sizeof(int4) + layered_dispatch_encoded_bytes(shape) +
        static_cast<uint64_t>(shape.topk) *
            (sizeof(int64_t) + sizeof(float));
}

}  // namespace deep_ep::internode_ll::layered_adaptive_detail
