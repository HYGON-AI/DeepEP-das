// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

namespace deep_ep {
namespace internode_ll {
namespace layered_adaptive_detail {

constexpr uint8_t kLayeredPeerWireAbiVersion = 1;

enum class LayeredPeerLayoutMode : uint8_t {
    kDense = 0,
    kCompact = 1,
};

struct LayeredPeerWireHeader {
    uint8_t abi_version;
    uint8_t generation;
    LayeredPeerLayoutMode layout_mode;
    uint16_t record_count;
    uint32_t payload_bytes;
};

constexpr uint64_t kLayeredPeerWireReady = uint64_t{1} << 63;
constexpr int kLayeredPeerPayloadShift = 16;
constexpr int kLayeredPeerLayoutShift = 48;
constexpr int kLayeredPeerGenerationShift = 50;
constexpr int kLayeredPeerAbiShift = 58;

__host__ __device__ constexpr uint64_t encode_layered_peer_wire_header(
        LayeredPeerLayoutMode layout_mode, uint32_t record_count,
        uint32_t payload_bytes, uint32_t generation) {
    return kLayeredPeerWireReady |
        static_cast<uint64_t>(record_count & 0xffffU) |
        (static_cast<uint64_t>(payload_bytes) << kLayeredPeerPayloadShift) |
        (static_cast<uint64_t>(layout_mode) << kLayeredPeerLayoutShift) |
        (static_cast<uint64_t>(generation & 0xffU) <<
         kLayeredPeerGenerationShift) |
        (static_cast<uint64_t>(kLayeredPeerWireAbiVersion) <<
         kLayeredPeerAbiShift);
}

__host__ __device__ constexpr LayeredPeerWireHeader
decode_layered_peer_wire_header(uint64_t value) {
    return {
        static_cast<uint8_t>((value >> kLayeredPeerAbiShift) & 0xfU),
        static_cast<uint8_t>((value >> kLayeredPeerGenerationShift) & 0xffU),
        static_cast<LayeredPeerLayoutMode>(
            (value >> kLayeredPeerLayoutShift) & 0x3U),
        static_cast<uint16_t>(value & 0xffffU),
        static_cast<uint32_t>(
            (value >> kLayeredPeerPayloadShift) & 0xffffffffU),
    };
}

__host__ __device__ constexpr bool is_valid_layered_peer_wire_header(
        uint64_t value, uint32_t expected_generation) {
    if ((value & kLayeredPeerWireReady) == 0)
        return false;
    const auto header = decode_layered_peer_wire_header(value);
    return header.abi_version == kLayeredPeerWireAbiVersion &&
        header.generation == (expected_generation & 0xffU) &&
        (header.layout_mode == LayeredPeerLayoutMode::kDense ||
         header.layout_mode == LayeredPeerLayoutMode::kCompact);
}

} // namespace layered_adaptive_detail
} // namespace internode_ll
} // namespace deep_ep
