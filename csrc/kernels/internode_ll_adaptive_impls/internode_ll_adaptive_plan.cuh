// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include "internode_ll_adaptive_common.cuh"

namespace deep_ep {
namespace internode_ll {
namespace layered_adaptive_detail {

// Slots map (destination node, original token) to a physical Compact record.
struct DispatchCompactPlanView {
    uint32_t* token_node_masks;
    int* peer_record_counts;
    // Physical incoming count is distinct from node_tokens' logical span.
    int* recv_record_counts;
    int* peer_layout_modes;
    int* recv_layout_modes;
    int* token_node_slots;
    uint32_t* compact_mode;
    uint32_t* plan_ready;
    uint32_t* combine_compact_mode;
};

__host__ __device__ constexpr size_t dispatch_compact_plan_words(
        int num_experts, int num_sms, int num_max_tokens) {
    return 2 * static_cast<size_t>(num_experts) + num_sms +
        static_cast<size_t>(num_max_tokens) + 4 * NUM_MAX_NODES +
        NUM_MAX_NODES * static_cast<size_t>(num_max_tokens) + 3;
}

__host__ __device__ __forceinline__ DispatchCompactPlanView
dispatch_compact_plan_view(void* workspace, int num_experts, int num_sms,
                           int num_max_dispatch_tokens_per_rank) {
    auto cursor = reinterpret_cast<uint32_t*>(workspace) +
        2 * num_experts + num_sms;
    DispatchCompactPlanView view{};
    view.token_node_masks = cursor;
    cursor += num_max_dispatch_tokens_per_rank;
    view.peer_record_counts = reinterpret_cast<int*>(cursor);
    cursor += NUM_MAX_NODES;
    view.recv_record_counts = reinterpret_cast<int*>(cursor);
    cursor += NUM_MAX_NODES;
    view.peer_layout_modes = reinterpret_cast<int*>(cursor);
    cursor += NUM_MAX_NODES;
    view.recv_layout_modes = reinterpret_cast<int*>(cursor);
    cursor += NUM_MAX_NODES;
    view.token_node_slots = reinterpret_cast<int*>(cursor);
    cursor += NUM_MAX_NODES * num_max_dispatch_tokens_per_rank;
    view.compact_mode = cursor++;
    view.plan_ready = cursor++;
    view.combine_compact_mode = cursor;
    return view;
}

// Compact Combine retains BF16 payloads and device-side original-token slots.
struct CombineCompactPlanView {
    // Bit node means this original token has a non-empty contribution for
    // that remote destination node.  The local-node bit is always clear.
    uint32_t* token_node_masks;
    // The original source rank independently rebuilds this mask from its
    // topk_idx.  It describes which remote-node compact slabs it will read.
    uint32_t* incoming_node_masks;
    int* peer_record_counts;
    // Per-peer release-path decisions.  A paired sender/receiver computes the
    // same decision from the same physical record count and dense token span.
    uint32_t* peer_compact_modes;
    uint32_t* incoming_compact_modes;
    // Indexed by (destination node, original token), -1 when no record.
    int* token_node_slots;
    // Indexed by (source node, original token), -1 when this source rank
    // expects no compact record from that remote node.
    int* incoming_node_slots;
};

__host__ __device__ constexpr size_t combine_compact_plan_bytes(int num_max_tokens) {
    const size_t metadata_words = 2 * static_cast<size_t>(num_max_tokens) +
        3 * NUM_MAX_NODES +
        2 * NUM_MAX_NODES * static_cast<size_t>(num_max_tokens);
    return metadata_words * sizeof(uint32_t);
}

__host__ __device__ __forceinline__ CombineCompactPlanView
combine_compact_plan_view(void* workspace, int num_max_tokens) {
    const auto plan_bytes = combine_compact_plan_bytes(num_max_tokens);
    auto cursor = reinterpret_cast<uint8_t*>(workspace) + NUM_WORKSPACE_BYTES -
        plan_bytes;
    CombineCompactPlanView view{};
    view.token_node_masks = reinterpret_cast<uint32_t*>(cursor);
    cursor += static_cast<size_t>(num_max_tokens) * sizeof(uint32_t);
    view.incoming_node_masks = reinterpret_cast<uint32_t*>(cursor);
    cursor += static_cast<size_t>(num_max_tokens) * sizeof(uint32_t);
    view.peer_record_counts = reinterpret_cast<int*>(cursor);
    cursor += NUM_MAX_NODES * sizeof(int);
    view.peer_compact_modes = reinterpret_cast<uint32_t*>(cursor);
    cursor += NUM_MAX_NODES * sizeof(uint32_t);
    view.incoming_compact_modes = reinterpret_cast<uint32_t*>(cursor);
    cursor += NUM_MAX_NODES * sizeof(uint32_t);
    view.token_node_slots = reinterpret_cast<int*>(cursor);
    cursor += static_cast<size_t>(NUM_MAX_NODES) * num_max_tokens * sizeof(int);
    view.incoming_node_slots = reinterpret_cast<int*>(cursor);
    return view;
}

} // namespace layered_adaptive_detail
} // namespace internode_ll
} // namespace deep_ep
