// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "configs.cuh"
#include "exception.cuh"
#include "launch.cuh"
#include "buffer.cuh"
#include "utils.cuh"
#include <cstdlib>
#include <cstdio>
#include <iostream>
#include <algorithm>
#include <vector>
#include <string>

// Four-node Combine has sparse per-token rank masks (balanced/hca_hot: two
// contributors per destination node), so it iterates set bits.  The 2N
// specialization keeps the original unrolled scan because its fixed-cost
// dynamic bit walk regresses the short path.
#include "hip/hip_runtime.h"

#include "shmem_wrapper.cuh"
#include "internode_ll_logfmt.cuh"

namespace deep_ep {

namespace internode_ll {
namespace layered_develop_detail {
__device__ __forceinline__ uint64_t get_nvl_buffer_p2p_ptr(
    const uint64_t* nvl_buffer_ptrs, int dst_rank, int low_latency_buffer_idx,
    size_t send_buffer_stride, size_t recv_buffer_stride, size_t member_offset,
    uint64_t member_base, uint64_t member_ptr,
    bool use_hdp = false) {
    const int idx = use_hdp ? (NUM_MAX_NVL_PEERS + dst_rank % NUM_MAX_NVL_PEERS)
                            : (dst_rank % NUM_MAX_NVL_PEERS);
    const size_t stride = use_hdp ? send_buffer_stride : recv_buffer_stride;
    return nvl_buffer_ptrs[idx] +
           static_cast<size_t>(low_latency_buffer_idx) * stride +
           member_offset + (member_ptr - member_base);
}

// Dispatch compact mode uses a small device-only plan in the existing
// low-latency workspace.  Slots are indexed by (destination node, original
// token), while payload slabs are indexed by the resulting physical slot.
// Keeping those identities separate is required for Combine's source-token
// metadata contract.
struct DispatchCompactPlanView {
    uint32_t* front_canary;
    uint32_t* token_node_masks;
    int* peer_record_counts;
    // Incoming compact count is a physical slab length.  It must not reuse
    // node_tokens: Combine interprets node_tokens as an original-token span.
    int* recv_record_counts;
    int* token_node_slots;
    uint64_t* checksum;
    uint32_t* invariant_errors;
    uint32_t* compact_mode;
    uint32_t* back_canary;
};

constexpr uint32_t kDispatchCompactFrontCanary = 0xC0DEC001U;
constexpr uint32_t kDispatchCompactBackCanary = 0xC0DEC0DEU;

__host__ __device__ __forceinline__ DispatchCompactPlanView
dispatch_compact_plan_view(void* workspace, int num_experts, int num_sms,
                           int num_max_dispatch_tokens_per_rank) {
    auto cursor = reinterpret_cast<uint32_t*>(workspace) + 2 * num_experts + num_sms;
    DispatchCompactPlanView view{};
    view.front_canary = cursor++;
    view.token_node_masks = cursor;
    cursor += num_max_dispatch_tokens_per_rank;
    view.peer_record_counts = reinterpret_cast<int*>(cursor);
    cursor += NUM_MAX_NODES;
    view.recv_record_counts = reinterpret_cast<int*>(cursor);
    cursor += NUM_MAX_NODES;
    view.token_node_slots = reinterpret_cast<int*>(cursor);
    cursor += NUM_MAX_NODES * num_max_dispatch_tokens_per_rank;
    if (reinterpret_cast<uintptr_t>(cursor) & (alignof(uint64_t) - 1))
        ++cursor;
    view.checksum = reinterpret_cast<uint64_t*>(cursor);
    cursor += sizeof(uint64_t) / sizeof(uint32_t);
    view.invariant_errors = cursor++;
    view.compact_mode = cursor++;
    view.back_canary = cursor;
    return view;
}

__global__ __launch_bounds__(256, 1) void dispatch_ll_layered_develop_plan(
        void* workspace, const int64_t* topk_idx, int num_tokens, int num_topk,
        int num_experts, int num_sms, int num_max_dispatch_tokens_per_rank,
        int nodes_nums, int local_node, bool validate, bool force_compact,
        bool auto_compact) {
    const int thread_id = static_cast<int>(threadIdx.x);
    const int lane_id = thread_id % kWarpSize;
    const int warp_id = thread_id / kWarpSize;
    const auto plan = dispatch_compact_plan_view(
        workspace, num_experts, num_sms, num_max_dispatch_tokens_per_rank);
    __shared__ uint64_t node_checksums[NUM_MAX_NODES];
    __shared__ uint32_t node_errors[NUM_MAX_NODES];

    if (thread_id < NUM_MAX_NODES) {
        plan.peer_record_counts[thread_id] = 0;
        plan.recv_record_counts[thread_id] = 0;
        node_checksums[thread_id] = 0;
        node_errors[thread_id] = 0;
    }
    const int num_local_node_experts = num_experts / nodes_nums;
    for (int token = thread_id; token < num_tokens; token += blockDim.x) {
        uint32_t token_node_mask = 0;
        #pragma unroll
        for (int topk_slot = 0; topk_slot < num_topk; ++topk_slot) {
            const int expert = static_cast<int>(
                __ldg(topk_idx + token * num_topk + topk_slot));
            if (expert >= 0)
                token_node_mask |= 1U << (expert / num_local_node_experts);
        }
        plan.token_node_masks[token] = token_node_mask;
    }
    __syncthreads();

    // Four plan waves independently assign deterministic prefix slots.  A
    // wave walks its node's tokens in 64-token chunks; ballot/popcount keeps
    // physical slots in original-token order without a serial thread-0 scan.
    if (warp_id < 4) {
        for (int node = warp_id; node < nodes_nums; node += 4) {
            int count = 0;
            uint64_t checksum = 0;
            uint32_t errors = 0;
            for (int base = 0; base < num_tokens; base += kWarpSize) {
                const int token = base + lane_id;
                const bool selected = token < num_tokens && node != local_node &&
                    (__ldg(plan.token_node_masks + token) & (1U << node));
                const uint64_t selected_lanes = __ballot(selected);
                const int slot = count + __popcll(
                    selected_lanes & ((uint64_t{1} << lane_id) - 1));
                if (token < num_tokens) {
                    plan.token_node_slots[
                        node * num_max_dispatch_tokens_per_rank + token] =
                        selected ? slot : -1;
                    if (selected) {
                        checksum += static_cast<uint64_t>(
                            (node + 1) * (token + 1) * (slot + 1));
                        errors += slot < 0 || slot >= num_tokens;
                    }
                }
                count += __popcll(selected_lanes);
            }
            const uint64_t checksum_sum = warp_reduce_sum(checksum);
            const uint32_t errors_sum = warp_reduce_sum(errors);
            if (lane_id == 0) {
                plan.peer_record_counts[node] = count;
                node_checksums[node] = checksum_sum;
                node_errors[node] = errors_sum + (count > num_tokens);
            }
        }
    }
    __syncthreads();

    if (thread_id == 0) {
        uint64_t checksum = 0;
        uint32_t errors = 0;
        int compact_records = 0;
        for (int node = 0; node < nodes_nums; ++node) {
            checksum += node_checksums[node];
            errors += node_errors[node];
            if (node != local_node)
                compact_records += plan.peer_record_counts[node];
        }
        // C0 has a deliberately slow but independent device proof.  It is
        // enabled only for correctness/canary tests, never profile runs.
        if (validate) {
            uint64_t expected_checksum = 0;
            uint32_t expected_records = 0;
            for (int node = 0; node < nodes_nums; ++node) {
                int expected_slot = 0;
                for (int token = 0; token < num_tokens; ++token) {
                    const bool selected = node != local_node &&
                        (plan.token_node_masks[token] & (1U << node));
                    const int slot = plan.token_node_slots[
                        node * num_max_dispatch_tokens_per_rank + token];
                    errors += selected ? (slot != expected_slot) : (slot != -1);
                    if (selected) {
                        expected_checksum += static_cast<uint64_t>(
                            (node + 1) * (token + 1) * (expected_slot + 1));
                        ++expected_slot;
                        ++expected_records;
                    }
                }
                errors += expected_slot != plan.peer_record_counts[node];
            }
            errors += expected_checksum != checksum;
            errors += expected_records >
                static_cast<uint32_t>(nodes_nums - 1) * num_tokens;
        }
        *plan.front_canary = kDispatchCompactFrontCanary;
        *plan.checksum = checksum;
        *plan.invariant_errors = errors;
        const int dense_records = (nodes_nums - 1) * num_tokens;
        // AUTO needs a material byte reduction: keep dense when less than 25%
        // of remote records disappear. force_compact is only a test override.
        *plan.compact_mode = force_compact ||
            (auto_compact && compact_records * 4 <= dense_records * 3);
        *plan.back_canary = kDispatchCompactBackCanary;
    }
}

// Compact Combine keeps the existing 14,336-B BF16 payload record. Original-token
// identity is deterministic device plan metadata, checked by the validation
// cross-rank checksum; it is not embedded in the RDMA payload.  The earlier
// 16-B inline header experiment failed its SHCA visibility contract.
constexpr uint32_t kCombineCompactFrontCanary = 0xC02E0001U;
constexpr uint32_t kCombineCompactBackCanary = 0xC02E00DEU;

struct CombineCompactPlanView {
    uint32_t* front_canary;
    // Bit node means this original token has a non-empty contribution for
    // that remote destination node.  The local-node bit is always clear.
    uint32_t* token_node_masks;
    // The original source rank independently rebuilds this mask from its
    // topk_idx.  It describes which remote-node compact slabs it will read.
    uint32_t* incoming_node_masks;
    int* peer_record_counts;
    int* incoming_record_counts;
    // Indexed by (destination node, original token), -1 when no record.
    int* token_node_slots;
    // Indexed by (destination node, physical slot), stores original token.
    // This is the compact identity/shadow slab, not an RDMA payload slab.
    int* slot_original_tokens;
    // Indexed by (source node, original token), -1 when this source rank
    // expects no compact record from that remote node.
    int* incoming_node_slots;
    uint64_t* checksum;
    uint64_t* incoming_checksum;
    // Checksums omit the node id, so the host checker can compare a
    // sender's egress sequence with the matching receiver ingress sequence.
    uint64_t* peer_identity_checksums;
    uint64_t* incoming_identity_checksums;
    uint32_t* invariant_errors;
    uint32_t* record_stride;
    uint32_t* total_records;
    uint32_t* incoming_total_records;
    uint32_t* back_canary;
};

__host__ __device__ constexpr size_t combine_compact_plan_bytes(int num_max_tokens) {
    const size_t metadata_words = 1 + 2 * static_cast<size_t>(num_max_tokens) +
        2 * NUM_MAX_NODES +
        3 * NUM_MAX_NODES * static_cast<size_t>(num_max_tokens);
    const size_t metadata_bytes = metadata_words * sizeof(uint32_t);
    const size_t checksum_offset =
        (metadata_bytes + alignof(uint64_t) - 1) &
        ~(alignof(uint64_t) - 1);
    return checksum_offset + (2 + 2 * NUM_MAX_NODES) * sizeof(uint64_t) +
        5 * sizeof(uint32_t);
}

__host__ __device__ __forceinline__ CombineCompactPlanView
combine_compact_plan_view(void* workspace, int num_max_tokens) {
    const auto plan_bytes = combine_compact_plan_bytes(num_max_tokens);
    auto cursor = reinterpret_cast<uint8_t*>(workspace) + NUM_WORKSPACE_BYTES -
        plan_bytes;
    CombineCompactPlanView view{};
    view.front_canary = reinterpret_cast<uint32_t*>(cursor);
    cursor += sizeof(uint32_t);
    view.token_node_masks = reinterpret_cast<uint32_t*>(cursor);
    cursor += static_cast<size_t>(num_max_tokens) * sizeof(uint32_t);
    view.incoming_node_masks = reinterpret_cast<uint32_t*>(cursor);
    cursor += static_cast<size_t>(num_max_tokens) * sizeof(uint32_t);
    view.peer_record_counts = reinterpret_cast<int*>(cursor);
    cursor += NUM_MAX_NODES * sizeof(int);
    view.incoming_record_counts = reinterpret_cast<int*>(cursor);
    cursor += NUM_MAX_NODES * sizeof(int);
    view.token_node_slots = reinterpret_cast<int*>(cursor);
    cursor += static_cast<size_t>(NUM_MAX_NODES) * num_max_tokens * sizeof(int);
    view.slot_original_tokens = reinterpret_cast<int*>(cursor);
    cursor += static_cast<size_t>(NUM_MAX_NODES) * num_max_tokens * sizeof(int);
    view.incoming_node_slots = reinterpret_cast<int*>(cursor);
    cursor += static_cast<size_t>(NUM_MAX_NODES) * num_max_tokens * sizeof(int);
    const auto checksum_addr =
        (reinterpret_cast<uintptr_t>(cursor) + alignof(uint64_t) - 1) &
        ~(static_cast<uintptr_t>(alignof(uint64_t) - 1));
    view.checksum = reinterpret_cast<uint64_t*>(checksum_addr);
    cursor = reinterpret_cast<uint8_t*>(view.checksum) + sizeof(uint64_t);
    view.incoming_checksum = reinterpret_cast<uint64_t*>(cursor);
    cursor += sizeof(uint64_t);
    view.peer_identity_checksums = reinterpret_cast<uint64_t*>(cursor);
    cursor += NUM_MAX_NODES * sizeof(uint64_t);
    view.incoming_identity_checksums = reinterpret_cast<uint64_t*>(cursor);
    cursor += NUM_MAX_NODES * sizeof(uint64_t);
    view.invariant_errors = reinterpret_cast<uint32_t*>(cursor);
    cursor += sizeof(uint32_t);
    view.record_stride = reinterpret_cast<uint32_t*>(cursor);
    cursor += sizeof(uint32_t);
    view.total_records = reinterpret_cast<uint32_t*>(cursor);
    cursor += sizeof(uint32_t);
    view.incoming_total_records = reinterpret_cast<uint32_t*>(cursor);
    cursor += sizeof(uint32_t);
    view.back_canary = reinterpret_cast<uint32_t*>(cursor);
    return view;
}

// Every active node is owned by one warp.  Within a warp, a lane owns exactly
// one (node, original-token) cell and, after ballot prefixing, one physical
// slot. All threads of this standalone validation CTA construct one complete plan.
__global__ __launch_bounds__(256, 1) void combine_ll_layered_develop_plan(
        void* workspace, const uint32_t* node_topk_froward_rank_mask,
        const int64_t* topk_idx, int num_topk, int num_experts,
        int num_combined_tokens, int num_max_dispatch_tokens_per_rank,
        int nodes_nums, int local_node, uint32_t record_stride,
        bool validate) {
    __shared__ uint64_t node_checksums[NUM_MAX_NODES];
    __shared__ uint64_t incoming_node_checksums[NUM_MAX_NODES];
    __shared__ uint64_t node_identity_checksums[NUM_MAX_NODES];
    __shared__ uint32_t node_errors[NUM_MAX_NODES];
    __shared__ uint32_t incoming_node_errors[NUM_MAX_NODES];
    __shared__ uint64_t incoming_node_identity_checksums[NUM_MAX_NODES];
    const int thread_id = static_cast<int>(threadIdx.x);
    const int lane_id = thread_id % kWarpSize;
    const int warp_id = thread_id / kWarpSize;
    const auto plan = combine_compact_plan_view(
        workspace, num_max_dispatch_tokens_per_rank);

    if (thread_id == 0) {
        *plan.front_canary = kCombineCompactFrontCanary;
        *plan.back_canary = kCombineCompactBackCanary;
        *plan.checksum = 0;
        *plan.incoming_checksum = 0;
        *plan.invariant_errors = 0;
        *plan.record_stride = record_stride;
        *plan.total_records = 0;
        *plan.incoming_total_records = 0;
    }
    for (int idx = thread_id; idx < num_max_dispatch_tokens_per_rank;
         idx += blockDim.x) {
        plan.token_node_masks[idx] = 0;
        plan.incoming_node_masks[idx] = 0;
    }
    for (int node = thread_id; node < NUM_MAX_NODES; node += blockDim.x) {
        plan.peer_record_counts[node] = 0;
        plan.incoming_record_counts[node] = 0;
        node_checksums[node] = 0;
        incoming_node_checksums[node] = 0;
        node_identity_checksums[node] = 0;
        incoming_node_identity_checksums[node] = 0;
        node_errors[node] = 0;
        incoming_node_errors[node] = 0;
    }
    for (int idx = thread_id;
         idx < NUM_MAX_NODES * num_max_dispatch_tokens_per_rank;
         idx += blockDim.x) {
        plan.token_node_slots[idx] = -1;
        plan.slot_original_tokens[idx] = -1;
        plan.incoming_node_slots[idx] = -1;
    }
    __syncthreads();

    for (int token = thread_id; token < num_combined_tokens;
         token += blockDim.x) {
        uint32_t egress_node_mask = 0;
        uint32_t incoming_node_mask = 0;
        for (int node = 0; node < nodes_nums; ++node) {
            const uint32_t rank_mask = __ldg(
                node_topk_froward_rank_mask +
                node * num_max_dispatch_tokens_per_rank + token);
            if (node != local_node && rank_mask != 0)
                egress_node_mask |= 1U << node;
        }
        const int experts_per_node = num_experts / nodes_nums;
        for (int topk_slot = 0; topk_slot < num_topk; ++topk_slot) {
            const int expert = static_cast<int>(__ldg(
                topk_idx + token * num_topk + topk_slot));
            if (expert >= 0) {
                const int node = expert / experts_per_node;
                if (node != local_node)
                    incoming_node_mask |= 1U << node;
            }
        }
        plan.token_node_masks[token] = egress_node_mask;
        plan.incoming_node_masks[token] = incoming_node_mask;
    }
    __syncthreads();

    if (warp_id < NUM_MAX_NODES && warp_id < nodes_nums) {
        const int node = warp_id;
        int count = 0;
        uint64_t checksum = 0;
        uint64_t identity_checksum = 0;
        uint32_t errors = 0;
        for (int base = 0; base < num_combined_tokens; base += kWarpSize) {
            const int token = base + lane_id;
            const bool selected = token < num_combined_tokens &&
                node != local_node &&
                (__ldg(plan.token_node_masks + token) & (1U << node));
            const uint64_t selected_lanes = __ballot(selected);
            const int slot = count + __popcll(
                selected_lanes & ((uint64_t{1} << lane_id) - 1));
            if (token < num_combined_tokens) {
                plan.token_node_slots[
                    node * num_max_dispatch_tokens_per_rank + token] =
                    selected ? slot : -1;
                if (selected) {
                    plan.slot_original_tokens[
                        node * num_max_dispatch_tokens_per_rank + slot] = token;
                    checksum += static_cast<uint64_t>(
                        (node + 1) * (token + 1) * (slot + 1));
                    identity_checksum += static_cast<uint64_t>(
                        (token + 1) * (slot + 1));
                    errors += slot < 0 ||
                        slot >= num_max_dispatch_tokens_per_rank;
                }
            }
            count += __popcll(selected_lanes);
        }
        const uint64_t checksum_sum = warp_reduce_sum(checksum);
        const uint64_t identity_checksum_sum =
            warp_reduce_sum(identity_checksum);
        const uint32_t errors_sum = warp_reduce_sum(errors);
        if (lane_id == 0) {
            plan.peer_record_counts[node] = count;
            node_checksums[node] = checksum_sum;
            node_identity_checksums[node] = identity_checksum_sum;
            node_errors[node] = errors_sum +
                (count > num_max_dispatch_tokens_per_rank);
        }

        int incoming_count = 0;
        uint64_t incoming_checksum = 0;
        uint64_t incoming_identity_checksum = 0;
        uint32_t incoming_errors = 0;
        for (int base = 0; base < num_combined_tokens; base += kWarpSize) {
            const int token = base + lane_id;
            const bool selected = token < num_combined_tokens &&
                node != local_node &&
                (__ldg(plan.incoming_node_masks + token) & (1U << node));
            const uint64_t selected_lanes = __ballot(selected);
            const int slot = incoming_count + __popcll(
                selected_lanes & ((uint64_t{1} << lane_id) - 1));
            if (token < num_combined_tokens) {
                plan.incoming_node_slots[
                    node * num_max_dispatch_tokens_per_rank + token] =
                    selected ? slot : -1;
                if (selected) {
                    incoming_checksum += static_cast<uint64_t>(
                        (node + 1) * (token + 1) * (slot + 1));
                    incoming_identity_checksum += static_cast<uint64_t>(
                        (token + 1) * (slot + 1));
                    incoming_errors += slot < 0 ||
                        slot >= num_max_dispatch_tokens_per_rank;
                }
            }
            incoming_count += __popcll(selected_lanes);
        }
        const uint64_t incoming_checksum_sum =
            warp_reduce_sum(incoming_checksum);
        const uint64_t incoming_identity_checksum_sum =
            warp_reduce_sum(incoming_identity_checksum);
        const uint32_t incoming_errors_sum = warp_reduce_sum(incoming_errors);
        if (lane_id == 0) {
            plan.incoming_record_counts[node] = incoming_count;
            incoming_node_checksums[node] = incoming_checksum_sum;
            incoming_node_identity_checksums[node] =
                incoming_identity_checksum_sum;
            incoming_node_errors[node] = incoming_errors_sum +
                (incoming_count > num_max_dispatch_tokens_per_rank);
        }
    }
    __syncthreads();

    if (thread_id == 0) {
        uint64_t checksum = 0;
        uint64_t incoming_checksum = 0;
        uint32_t errors = 0;
        uint32_t total_records = 0;
        uint32_t popcount_records = 0;
        uint32_t incoming_total_records = 0;
        uint32_t incoming_popcount_records = 0;
        for (int token = 0; token < num_combined_tokens; ++token)
            popcount_records += __popc(plan.token_node_masks[token]);
        for (int token = 0; token < num_combined_tokens; ++token)
            incoming_popcount_records +=
                __popc(plan.incoming_node_masks[token]);

        for (int node = 0; node < nodes_nums; ++node) {
            checksum += node_checksums[node];
            incoming_checksum += incoming_node_checksums[node];
            errors += node_errors[node];
            errors += incoming_node_errors[node];
            const int count = plan.peer_record_counts[node];
            const int incoming_count = plan.incoming_record_counts[node];
            if (node == local_node)
                errors += count != 0 || incoming_count != 0;
            else {
                total_records += count;
                incoming_total_records += incoming_count;
            }

            if (!validate)
                continue;
            int expected_slot = 0;
            for (int token = 0; token < num_combined_tokens; ++token) {
                const bool selected = node != local_node &&
                    (plan.token_node_masks[token] & (1U << node));
                const int slot = plan.token_node_slots[
                    node * num_max_dispatch_tokens_per_rank + token];
                errors += selected ? (slot != expected_slot) : (slot != -1);
                if (selected) {
                    errors += plan.slot_original_tokens[
                        node * num_max_dispatch_tokens_per_rank + slot] != token;
                    ++expected_slot;
                }
            }
            errors += expected_slot != count;
            for (int slot = expected_slot;
                 slot < num_max_dispatch_tokens_per_rank; ++slot) {
                errors += plan.slot_original_tokens[
                    node * num_max_dispatch_tokens_per_rank + slot] != -1;
            }

            int expected_incoming_slot = 0;
            for (int token = 0; token < num_combined_tokens; ++token) {
                const bool selected = node != local_node &&
                    (plan.incoming_node_masks[token] & (1U << node));
                const int slot = plan.incoming_node_slots[
                    node * num_max_dispatch_tokens_per_rank + token];
                errors += selected ? (slot != expected_incoming_slot) :
                    (slot != -1);
                expected_incoming_slot += selected;
            }
            errors += expected_incoming_slot != incoming_count;
        }
        errors += total_records != popcount_records;
        errors += incoming_total_records != incoming_popcount_records;
        errors += *reinterpret_cast<volatile uint32_t*>(plan.front_canary) !=
            kCombineCompactFrontCanary;
        errors += *reinterpret_cast<volatile uint32_t*>(plan.back_canary) !=
            kCombineCompactBackCanary;
        errors += *plan.record_stride != record_stride;
        *plan.checksum = checksum;
        *plan.incoming_checksum = incoming_checksum;
        for (int node = 0; node < NUM_MAX_NODES; ++node) {
            plan.peer_identity_checksums[node] =
                node_identity_checksums[node];
            plan.incoming_identity_checksums[node] =
                incoming_node_identity_checksums[node];
        }
        *plan.invariant_errors = errors;
        *plan.total_records = total_records;
        *plan.incoming_total_records = incoming_total_records;
    }
}

//
__global__ __launch_bounds__(256, 1) void
combine_ll_layered_develop_plan_release(
        void* workspace, const uint32_t* node_topk_froward_rank_mask,
        const int64_t* topk_idx, int num_topk, int num_experts,
        int num_combined_tokens, int num_max_dispatch_tokens_per_rank,
        int nodes_nums, int local_node) {
    const int thread_id = static_cast<int>(threadIdx.x);
    const int lane_id = thread_id % kWarpSize;
    const int warp_id = thread_id / kWarpSize;
    const auto plan = combine_compact_plan_view(
        workspace, num_max_dispatch_tokens_per_rank);

    if (thread_id < NUM_MAX_NODES)
        plan.peer_record_counts[thread_id] = 0;

    const int experts_per_node = num_experts / nodes_nums;
    for (int token = thread_id; token < num_combined_tokens;
         token += blockDim.x) {
        uint32_t egress_node_mask = 0;
        uint32_t incoming_node_mask = 0;
        for (int node = 0; node < nodes_nums; ++node) {
            const uint32_t rank_mask = __ldg(
                node_topk_froward_rank_mask +
                node * num_max_dispatch_tokens_per_rank + token);
            if (node != local_node && rank_mask != 0)
                egress_node_mask |= 1U << node;
        }
        for (int topk_slot = 0; topk_slot < num_topk; ++topk_slot) {
            const int expert = static_cast<int>(__ldg(
                topk_idx + token * num_topk + topk_slot));
            if (expert >= 0) {
                const int node = expert / experts_per_node;
                if (node != local_node)
                    incoming_node_mask |= 1U << node;
            }
        }
        plan.token_node_masks[token] = egress_node_mask;
        plan.incoming_node_masks[token] = incoming_node_mask;
    }
    __syncthreads();

    if (warp_id < NUM_MAX_NODES && warp_id < nodes_nums) {
        const int node = warp_id;
        int peer_count = 0;
        int incoming_count = 0;
        for (int base = 0; base < num_combined_tokens; base += kWarpSize) {
            const int token = base + lane_id;
            const bool egress_selected = token < num_combined_tokens &&
                node != local_node &&
                (__ldg(plan.token_node_masks + token) & (1U << node));
            const bool incoming_selected = token < num_combined_tokens &&
                node != local_node &&
                (__ldg(plan.incoming_node_masks + token) & (1U << node));
            const uint64_t egress_lanes = __ballot(egress_selected);
            const uint64_t incoming_lanes = __ballot(incoming_selected);
            const int peer_slot = peer_count + __popcll(
                egress_lanes & ((uint64_t{1} << lane_id) - 1));
            const int incoming_slot = incoming_count + __popcll(
                incoming_lanes & ((uint64_t{1} << lane_id) - 1));
            if (egress_selected) {
                plan.token_node_slots[
                    node * num_max_dispatch_tokens_per_rank + token] =
                    peer_slot;
            }
            if (incoming_selected) {
                plan.incoming_node_slots[
                    node * num_max_dispatch_tokens_per_rank + token] =
                    incoming_slot;
            }
            peer_count += __popcll(egress_lanes);
            incoming_count += __popcll(incoming_lanes);
        }
        if (lane_id == 0)
            plan.peer_record_counts[node] = peer_count;
    }
}

__device__ void grid_barrier(
        int* global_counter, int num_blocks, bool dispatch = true,
        int barrierOrder = 0, int magic = 0, int rank = 0,
        int num_tokens = 0, int num_max_dispatch_tokens_per_rank = 0,
        int num_experts = 0, int num_ranks = 0, int num_topk = 0,
        int hidden = 0) {
    volatile int ret;
    __syncthreads();
    __threadfence();
    if (threadIdx.x == 0 ) {
        ret = __hip_atomic_fetch_add(&global_counter[0], 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int current_counter = __hip_atomic_load(global_counter, __ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT);
        while (current_counter < num_blocks) {
            current_counter = __hip_atomic_load(global_counter, __ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT);
            __builtin_amdgcn_s_sleep(NUM_WAIT_CYCLES_TIMES_64);
        };
    }
    __syncthreads();
}

template <typename dtype_t>
__host__ __device__ dtype_t ceil_div(dtype_t a, dtype_t b) {
    return (a + b - 1) / b;
}

struct LayeredOptLaunchConfig {
    int num_sms;
    int num_warp_groups;
    int num_warps_per_group;
    int num_warps;
};

inline LayeredOptLaunchConfig get_layered_opt_launch_config(int num_experts, int num_ranks,
                                                            int num_device_sms, int preferred_min_num_sms,
                                                            int max_num_sms, int min_num_warps,
                                                            int max_num_warps = 16) {
    EP_HOST_ASSERT(num_experts > 0);
    EP_HOST_ASSERT(num_ranks % NUM_MAX_NVL_PEERS == 0);
    const int nodes_nums = num_ranks / NUM_MAX_NVL_PEERS;
    EP_HOST_ASSERT(nodes_nums > 0);
    EP_HOST_ASSERT(num_experts % nodes_nums == 0);
    EP_HOST_ASSERT(num_device_sms > 0 and preferred_min_num_sms > 0 and
                   max_num_sms >= preferred_min_num_sms);
    EP_HOST_ASSERT(min_num_warps > 0 and min_num_warps <= max_num_warps);

    const int num_local_node_experts = num_experts / nodes_nums;
    const int upper_num_sms = num_device_sms < max_num_sms ? num_device_sms : max_num_sms;
    for (int effective_num_sms = upper_num_sms;
         effective_num_sms >= preferred_min_num_sms; --effective_num_sms) {
        if (num_experts % effective_num_sms != 0 or effective_num_sms % nodes_nums != 0)
            continue;
        const int num_warp_groups = num_experts / effective_num_sms;
        const int num_warps_per_group = num_warp_groups == 0 ? 0 : max_num_warps / num_warp_groups;
        const int num_warps = num_warp_groups * num_warps_per_group;
        if (num_warps_per_group > 0 and
            num_local_node_experts % num_warp_groups == 0 and
            min_num_warps <= num_warps and num_warps >= nodes_nums) { // If num_warps is less than nodes_nums, the first warp of a different block can also be used to initiate an IBGDA task.
            return {effective_num_sms, num_warp_groups, num_warps_per_group, num_warps};
        }
    }

    if (nodes_nums == 1) {
        const int min_num_warp_groups = ceil_div(num_experts, upper_num_sms);
        for (int num_warp_groups = min_num_warp_groups;
             num_warp_groups <= max_num_warps; ++num_warp_groups) {
            const int num_warps_per_group = max_num_warps / num_warp_groups;
            const int num_warps = num_warp_groups * num_warps_per_group;
            const int num_sms = ceil_div(num_experts, num_warp_groups);
            if (num_warps_per_group > 0 and min_num_warps <= num_warps and
                num_sms <= upper_num_sms) {
                return {num_sms, num_warp_groups, num_warps_per_group, num_warps};
            }
        }
    } else {
        // Multi-node layered kernels require an exact expert mapping per node.
        // Keep that constraint, but allow fewer SMs when top-k needs more warps.
        const int fallback_upper_num_sms =
            upper_num_sms < preferred_min_num_sms ? upper_num_sms : preferred_min_num_sms - 1;
        for (int effective_num_sms = fallback_upper_num_sms;
             effective_num_sms > 0; --effective_num_sms) {
            if (num_experts % effective_num_sms != 0 or effective_num_sms % nodes_nums != 0)
                continue;
            const int num_warp_groups = num_experts / effective_num_sms;
            const int num_warps_per_group =
                num_warp_groups == 0 ? 0 : max_num_warps / num_warp_groups;
            const int num_warps = num_warp_groups * num_warps_per_group;
            if (num_warps_per_group > 0 and
                num_local_node_experts % num_warp_groups == 0 and
                min_num_warps <= num_warps and num_warps >= nodes_nums) {
                return {effective_num_sms, num_warp_groups, num_warps_per_group, num_warps};
            }
        }
    }

    EP_HOST_ASSERT(false and "Unsupported layered opt expert layout");
    return {1, 1, max_num_warps, max_num_warps};
}

__device__ __forceinline__ void
internode_ll_putmem_nbi(void* dst_ptr, void* src_ptr,
                        int num_ranks, int dst_rank, int expert_idx,
                        int msg_bytes) {
#if defined(FORCE_DUSHMEM_API)
        internode::shmemx_int8_put_nbi_warp(
            reinterpret_cast<signed char*>(dst_ptr), reinterpret_cast<signed char*>(src_ptr),
            msg_bytes, dst_rank);
#else
    #if defined(ROCM_DISABLE_MULTIQP)
        internode::shmemx_int8_put_nbi_warp(
            reinterpret_cast<signed char*>(dst_ptr), reinterpret_cast<signed char*>(src_ptr),
            msg_bytes, dst_rank);
    #else
        internode::shmemx_int8_put_nbi_warp_dp(
            reinterpret_cast<signed char*>(dst_ptr), reinterpret_cast<signed char*>(src_ptr),
            msg_bytes, (expert_idx + 1) * num_ranks + dst_rank, dst_rank);
    #endif
#endif // defined(FORCE_DUSHMEM_API)
}

__device__ __forceinline__ void
internode_ll_long_atomic_add(long* dest, const long &value,
                             int num_ranks, int dst_rank, int expert_idx) {
#if defined(FORCE_DUSHMEM_API)
        internode::shmem_long_atomic_add(dest, value, dst_rank);
#else
        #if defined(ROCM_DISABLE_MULTIQP)
        internode::shmem_long_atomic_add(dest, value, dst_rank);
        #else
        internode::shmem_long_atomic_add_dp(dest, value,
            (expert_idx + 1) * num_ranks + dst_rank, dst_rank);
        #endif
#endif // defined(FORCE_DUSHMEM_API)
}

__device__ __forceinline__ void
internode_ll_long_atomic_add_thread(long* dest, const long &value,
                                    int num_ranks, int dst_rank, int expert_idx) {
#if defined(ROCM_DISABLE_MULTIQP)
    internode::shmem_long_atomic_add(dest, value, dst_rank);
#else
    internode::shmem_long_atomic_add_dp_thread(dest, value,
        (expert_idx + 1) * num_ranks + dst_rank, dst_rank);
#endif
}

template <int kQuantType, int kNumElemsPerRead, typename SrcT, typename DstT>
__forceinline__ __device__ void pack_quantized_values(
    const SrcT* src_values, float scale, DstT& dst_vec) {

    if constexpr (kQuantType == 1) {
        auto int8_ptr = reinterpret_cast<int8_t*>(&dst_vec);
        #pragma unroll
        for (int j = 0; j < kNumElemsPerRead; ++j) {
            float fp32_value_scaled = static_cast<float>(src_values[j]) * scale;
            int8_ptr[j] = static_cast<int8_t>(nearbyintf(fp32_value_scaled));
        }
    } else {
        auto fp8x2_ptr = reinterpret_cast<__hip_fp8x2_storage_t*>(&dst_vec);
        #pragma unroll
        for (int j = 0; j < kNumElemsPerRead; j += 2) {
            float2 fp32x2 = {static_cast<float>(src_values[j]) * scale, static_cast<float>(src_values[j + 1]) * scale};

            if constexpr (kQuantType == 4) {
                // FP8 E5M2
                fp8x2_ptr[j / 2] = __hip_cvt_float2_to_fp8x2(fp32x2, __HIP_SATFINITE, __HIP_E5M2);
            } else {
                fp8x2_ptr[j / 2] = __hip_cvt_float2_to_fp8x2(fp32x2, __HIP_SATFINITE, __HIP_E4M3);
            }
        }
    }
}


} // namespace layered_develop_detail

using layered_develop_detail::get_nvl_buffer_p2p_ptr;
using layered_develop_detail::grid_barrier;
using layered_develop_detail::ceil_div;
using layered_develop_detail::LayeredOptLaunchConfig;
using layered_develop_detail::get_layered_opt_launch_config;
using layered_develop_detail::internode_ll_putmem_nbi;
using layered_develop_detail::internode_ll_long_atomic_add;
using layered_develop_detail::internode_ll_long_atomic_add_thread;
using layered_develop_detail::pack_quantized_values;
using layered_develop_detail::DispatchCompactPlanView;
using layered_develop_detail::dispatch_compact_plan_view;
using layered_develop_detail::kDispatchCompactFrontCanary;
using layered_develop_detail::kDispatchCompactBackCanary;

template <int kHidden, int kQuantType=0, int kQuantGroupSize=0,
          bool kDenseSkipZero=false, bool kCompact=false, bool kAdaptive=false>
__global__ __launch_bounds__(1024, 1) void
dispatch_ll_layered_develop(void* packed_recv_x, void* packed_recv_x_scales,
         int64_t* packed_recv_src_info, float* packed_recv_weights_info, int64_t* packed_recv_layout_range,
         int* packed_recv_count,
         int* global_atomic_counter,
         int*  recv_token_unique_map,
         int*  recv_token_unique_counter,
         int64_t* recv_token_meta,
         void* rdma_recv_x, int64_t* rdma_recv_count, int64_t* rdma_node_recv_flag, void* rdma_x,
         const void* x, const int64_t* topk_idx, const float* topk_weights, uint32_t* node_topk_froward_rank_mask, int* node_tokens,
         int* atomic_counter_per_expert, int* atomic_finish_counter_per_expert,
         int64_t* next_clean, int num_next_clean_int, int64_t* next_clean_node_tokens, int num_next_clean_node_tokens, int magic,
         int num_tokens, int num_max_dispatch_tokens_per_rank,
         int num_topk, int num_experts, int rank, int num_ranks, volatile uint32_t* curr_xdp_reg,
         void** nvl_buffer_ptrs, int low_latency_buffer_idx, size_t signaling_buffer_bytes_aligned,
          size_t send_buffer_bytes, size_t send_buffer_stride, size_t recv_buffer_stride,
          int num_warp_groups, int num_warps_per_group, int grouped_sms,
          void* workspace, bool fp8_round_scale) {
    const auto sm_id = static_cast<int>(blockIdx.x);
    const auto thread_id = static_cast<int>(threadIdx.x);
    const auto warp_id = thread_id / kWarpSize, lane_id = get_lane_id();
    const auto num_sms = static_cast<int>(gridDim.x);
    const auto num_warps = num_warp_groups * num_warps_per_group;
    const auto num_local_experts = num_experts / num_ranks;
    const auto warp_group_id = warp_id / num_warps_per_group;
    const auto sub_warp_id = warp_id % num_warps_per_group;
    const auto responsible_expert_idx = sm_id * num_warp_groups + warp_group_id;
    const auto nodes_nums = num_ranks / NUM_MAX_NVL_PEERS;
    const auto local_node = rank / NUM_MAX_NVL_PEERS;
    const auto num_local_node_experts = num_experts / nodes_nums;
    __shared__ uint64_t nvl_buffer_ptrs_shared[2 * NUM_MAX_NVL_PEERS];
    __shared__ uint64_t compact_payload_ptrs[kCompact ? NUM_MAX_NODES : 1];
    __shared__ uint64_t compact_scale_ptrs[kCompact ? NUM_MAX_NODES : 1];
    __shared__ uint64_t compact_topk_ptrs[kCompact ? NUM_MAX_NODES : 1];
    __shared__ uint64_t compact_topk_weight_ptrs[kCompact ? NUM_MAX_NODES : 1];
    if (thread_id < 2 * NUM_MAX_NVL_PEERS)
        nvl_buffer_ptrs_shared[thread_id] = reinterpret_cast<uint64_t>(nvl_buffer_ptrs[thread_id]);
    // __syncthreads();

    constexpr bool kUseQuant8Bit = kQuantType > 0;
    constexpr bool kUseUE8M0 = kQuantType == 3;
    using scale_t = std::conditional_t<kUseUE8M0, uint8_t, float>;
    using packed_t = std::conditional_t<kUseUE8M0, uint32_t, float>;
    EP_STATIC_ASSERT(sizeof(packed_t) % sizeof(scale_t) == 0, "Invalid vector length");

    // Quantization staffs
    constexpr int kNumPerChannels = QUANTIZATION_GROUPSIZE;
    constexpr int kNumScales = kHidden / kNumPerChannels;
    constexpr int num_scales = kNumScales;
    const size_t hidden_bytes = kHidden * (kUseQuant8Bit ? sizeof(__hip_fp8_storage_t) : sizeof(hip_bfloat16));
    const size_t hidden_int4 = hidden_bytes / sizeof(int4);

    // Message package: hidden data, quant scales, index at source
    // NOTES: currently we have 3 reserved int fields for future use
    using vec_t = typename std::conditional<kUseQuant8Bit, int2, int4>::type;
    const size_t num_bytes_per_msg = sizeof(int4) +
        (kUseQuant8Bit ? (kHidden + kNumScales * sizeof(float)) : (kHidden * sizeof(hip_bfloat16)));
    const size_t num_int4_per_msg = num_bytes_per_msg / sizeof(int4);
    EP_DEVICE_ASSERT(num_bytes_per_msg % sizeof(int4) == 0);

    const size_t num_bytes_per_dispatch_msg_ll_opt = sizeof(int4) + std::max(kHidden * sizeof(hip_bfloat16), kHidden + num_scales * sizeof(float)); // same as config.hpp
    const auto num_bytes_per_msg_per_rank = num_tokens * num_bytes_per_msg + num_tokens * num_topk * sizeof(int64_t) + num_tokens * num_topk * sizeof(float);
    const auto max_num_bytes_per_msg_per_rank = num_max_dispatch_tokens_per_rank * (num_bytes_per_dispatch_msg_ll_opt + num_topk * sizeof(int64_t) + num_topk * sizeof(float));
    const auto ori_dispatch_recv_bytes = num_experts * num_max_dispatch_tokens_per_rank * num_bytes_per_dispatch_msg_ll_opt;
    // Compact peer slabs follow the original local dense region.  Each slab
    // has dense capacity but only its prefix [0, peer_record_count) is sent.
    const auto compact_peer_slabs = reinterpret_cast<uint8_t*>(rdma_x) +
        max_num_bytes_per_msg_per_rank;
    // Expert counts
    constexpr int kNumMaxWarpGroups = 32;
    __shared__ int shared_num_tokens_sent_per_expert[kNumMaxWarpGroups];
    __shared__ int shared_slot_idx;
    constexpr int kNumElemsPerRead = sizeof(int4) / sizeof(hip_bfloat16);
    constexpr int kNumThreadPerGroup = QUANTIZATION_GROUPSIZE / kNumElemsPerRead;
    EP_DEVICE_ASSERT(kHidden % kNumElemsPerRead == 0);
    EP_STATIC_ASSERT(kNumElemsPerRead * kWarpSize % kNumPerChannels == 0, "Invalid vectorization");
    const auto num_threads = num_warps * kWarpSize;
    const size_t hidden_bf16_int4 = kHidden / kNumElemsPerRead;
    int local_node_expert_begin_idx = (num_local_node_experts) * local_node;
    int local_node_expert_end_idx = (num_local_node_experts) * (local_node + 1) - 1;
    DispatchCompactPlanView compact_plan{};
    bool compact_enabled = false;
    if constexpr (kCompact) {
        compact_plan = dispatch_compact_plan_view(
            workspace, num_experts, num_sms, num_max_dispatch_tokens_per_rank);
        if constexpr (kAdaptive)
            compact_enabled = __ldg(compact_plan.compact_mode) != 0;
        else
            compact_enabled = true;
        if (sm_id == 0 && thread_id == 0) {
            EP_DEVICE_ASSERT(*compact_plan.front_canary == kDispatchCompactFrontCanary);
            EP_DEVICE_ASSERT(*compact_plan.back_canary == kDispatchCompactBackCanary);
            EP_DEVICE_ASSERT(*compact_plan.invariant_errors == 0);
        }
    }
    auto cta_remote_node_masks =
        reinterpret_cast<uint32_t*>(atomic_finish_counter_per_expert + num_experts);
    uint32_t cta_remote_node_mask = 0;
    // copy token and topk to Symmetric memory
    for (int token_idx = sm_id; token_idx < num_tokens; token_idx += num_sms) {
        const auto x_int4 = reinterpret_cast<const int4*>(x) + token_idx * hidden_bf16_int4;
        const auto rdma_x_src_idx = reinterpret_cast<int*>(reinterpret_cast<uint8_t*>(rdma_x) + token_idx * num_bytes_per_msg); // add node offset, num_topk <= 8
        const auto rdma_x_vec = reinterpret_cast<vec_t*>(reinterpret_cast<uint8_t*>(rdma_x_src_idx) + sizeof(int4));
        const auto rdma_x_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(rdma_x_vec) + hidden_bytes);
        const auto rdma_x_topk = reinterpret_cast<int64_t*>(reinterpret_cast<uint8_t*>(rdma_x) + num_tokens * num_bytes_per_msg + token_idx * num_topk * sizeof(int64_t)); // The first area stores the token, and then the topk, and then topk_weights
        const auto rdma_x_topk_weights = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(rdma_x) +
                                    num_tokens * num_bytes_per_msg + num_tokens * num_topk * sizeof(int64_t) + token_idx * num_topk * sizeof(float)); // The first area stores the token, and then the topk.
        const uint32_t compact_remote_node_mask = compact_enabled
            ? (__ldg(compact_plan.token_node_masks + token_idx) & ~(1U << local_node))
            : 0;
        if constexpr (kCompact) {
            if (compact_enabled) {
            if (thread_id < nodes_nums) {
                const int node = thread_id;
                if (compact_remote_node_mask & (1U << node)) {
                    const int slot = compact_plan.token_node_slots[
                        node * num_max_dispatch_tokens_per_rank + token_idx];
                    const int count = compact_plan.peer_record_counts[node];
                    EP_DEVICE_ASSERT(slot >= 0 && slot < count);
                    auto peer_base = compact_peer_slabs +
                        node * max_num_bytes_per_msg_per_rank;
                    auto payload = peer_base + slot * num_bytes_per_msg + sizeof(int4);
                    compact_payload_ptrs[node] = reinterpret_cast<uint64_t>(payload);
                    compact_scale_ptrs[node] = reinterpret_cast<uint64_t>(payload + hidden_bytes);
                    compact_topk_ptrs[node] = reinterpret_cast<uint64_t>(
                        peer_base + count * num_bytes_per_msg +
                        slot * num_topk * sizeof(int64_t));
                    compact_topk_weight_ptrs[node] = reinterpret_cast<uint64_t>(
                        peer_base + count * num_bytes_per_msg +
                        count * num_topk * sizeof(int64_t) +
                        slot * num_topk * sizeof(float));
                } else {
                    compact_payload_ptrs[node] = 0;
                    compact_scale_ptrs[node] = 0;
                    compact_topk_ptrs[node] = 0;
                    compact_topk_weight_ptrs[node] = 0;
                }
            }
            __syncthreads();
            }
        }
        // Overlap top-k index read and source token index write
        //
        if constexpr (kDenseSkipZero) {
            if (warp_id == 0) {
                const auto dst_expert_idx = lane_id < num_topk
                    ? static_cast<int>(__ldg(topk_idx + token_idx * num_topk + lane_id))
                    : -1;
                if (lane_id < num_topk)
                    rdma_x_topk[lane_id] = dst_expert_idx;

                uint32_t token_node_mask = dst_expert_idx >= 0
                    ? (1U << (dst_expert_idx / num_local_node_experts))
                    : 0;
                token_node_mask = warp_reduce_or(token_node_mask);
                if (lane_id == 0)
                    cta_remote_node_mask |= token_node_mask;
            }
        } else {
            if (warp_id == 0 && lane_id < num_topk)
                rdma_x_topk[lane_id] =
                    (__ldg(topk_idx + token_idx * num_topk + lane_id));
        }
        if (warp_id == 1 && lane_id < num_topk) {
            rdma_x_topk_weights[lane_id] = (__ldg(topk_weights + token_idx * num_topk + lane_id));
        }
        thread_id == (2 * kWarpSize) ? (*rdma_x_src_idx = token_idx) : 0;
        if constexpr (kCompact) {
            for (int node = 0; node < nodes_nums; ++node) {
                if (!(compact_remote_node_mask & (1U << node)))
                    continue;
                auto compact_src_idx = reinterpret_cast<int*>(
                    compact_payload_ptrs[node] - sizeof(int4));
                auto compact_topk = reinterpret_cast<int64_t*>(compact_topk_ptrs[node]);
                auto compact_topk_weights = reinterpret_cast<float*>(
                    compact_topk_weight_ptrs[node]);
                if (warp_id == 0 && lane_id < num_topk)
                    compact_topk[lane_id] = __ldg(topk_idx + token_idx * num_topk + lane_id);
                if (warp_id == 1 && lane_id < num_topk)
                    compact_topk_weights[lane_id] =
                        __ldg(topk_weights + token_idx * num_topk + lane_id);
                if (thread_id == 2 * kWarpSize)
                    *compact_src_idx = token_idx;
            }
        }

        __shared__ float channel_amaxf[kNumScales];
        if constexpr(kUseQuant8Bit && kQuantGroupSize == 0) {
            if (thread_id < kNumScales)
                channel_amaxf[thread_id] = 0.0f;
            __syncthreads();
        }

        // Quant cast
        #pragma unroll
        for (int i = thread_id; i < hidden_bf16_int4; i += num_threads) {
            // Read
            auto int4_value = __ldg(x_int4 + i);

            if constexpr (kUseQuant8Bit) {
                // Calculate local amax
                auto bf16_values = reinterpret_cast<hip_bfloat16*>(&int4_value);
                float fp32_values[kNumElemsPerRead];
                float amax = 0.0f, scale, scale_inv;
                #pragma unroll
                for (int j = 0; j < kNumElemsPerRead; ++ j) {
                    fp32_values[j] = static_cast<float>(bf16_values[j]);
                    amax = fmaxf(amax, fabsf(fp32_values[j]));
                }
                EP_STATIC_ASSERT(kNumElemsPerRead * kWarpSize / kNumPerChannels == 4, "Invalid vectorization");
                amax = warp_reduce_max<kNumThreadPerGroup>(amax);
                const int scale_offset = i * kNumElemsPerRead / QUANTIZATION_GROUPSIZE;

                if constexpr(kQuantGroupSize == 0) {
                    channel_amaxf[scale_offset] = fmaxf(amax, channel_amaxf[scale_offset]);
                } else {
                    calculate_quant8bit_scales<kQuantType>(amax, scale, scale_inv, fp8_round_scale);
                    if (lane_id % kNumThreadPerGroup == 0) {
                        rdma_x_scales[scale_offset] = scale_inv;
                        if constexpr (kCompact) {
                            for (int node = 0; node < nodes_nums; ++node) {
                                if (!(compact_remote_node_mask & (1U << node)))
                                    continue;
                                auto compact_scales = reinterpret_cast<float*>(
                                    compact_scale_ptrs[node]);
                                compact_scales[scale_offset] = scale_inv;
                            }
                        }
                    }

                    // Cast into send buffer
                    vec_t int2_value;
                    pack_quantized_values<kQuantType, kNumElemsPerRead>(fp32_values, scale, int2_value);
                    rdma_x_vec[i] = int2_value;
                    if constexpr (kCompact) {
                        for (int node = 0; node < nodes_nums; ++node) {
                            if (!(compact_remote_node_mask & (1U << node)))
                                continue;
                            auto compact_vec = reinterpret_cast<vec_t*>(
                                compact_payload_ptrs[node]);
                            compact_vec[i] = int2_value;
                        }
                    }
                }
            } else {
                // Reinterpret-cast is for C++14 compatibility
                const auto value = *reinterpret_cast<vec_t*>(&int4_value);
                rdma_x_vec[i] = value;
                if constexpr (kCompact) {
                    for (int node = 0; node < nodes_nums; ++node) {
                        if (!(compact_remote_node_mask & (1U << node)))
                            continue;
                        auto compact_vec = reinterpret_cast<vec_t*>(
                            compact_payload_ptrs[node]);
                        compact_vec[i] = value;
                    }
                }
            }
        }
        __syncthreads();

        if constexpr(kUseQuant8Bit && kQuantGroupSize == 0) {
            float amax_per_token = 0.0f;
            for (int s = 0; s < kNumScales; s += kWarpSize) {
                int src_idx = s + lane_id;
                float tmp_amaxf = 0.0f;
                if (src_idx < kNumScales)
                    tmp_amaxf = channel_amaxf[src_idx];
                tmp_amaxf = warp_reduce_max<kWarpSize>(tmp_amaxf);
                channel_amaxf[0] = fmaxf(tmp_amaxf, channel_amaxf[0]);
                __syncthreads();
            }
            amax_per_token = channel_amaxf[0];

            float scale, scale_inv;
            calculate_quant8bit_scales<kQuantType>(amax_per_token, scale, scale_inv, fp8_round_scale);
            if (thread_id == 0)
                rdma_x_scales[0] = scale_inv;

            for (int i = thread_id; i < hidden_bf16_int4; i += num_threads) {
                auto int4_value = __ldg(x_int4 + i);
                auto bf16_values = reinterpret_cast<hip_bfloat16*>(&int4_value);
                vec_t int2_value;
                pack_quantized_values<kQuantType, kNumElemsPerRead>(bf16_values, scale, int2_value);
                rdma_x_vec[i] = int2_value;
            }
            __syncthreads();
        }
    }
    if constexpr (kDenseSkipZero) {
        if (thread_id == 0)
            cta_remote_node_masks[sm_id] = cta_remote_node_mask;
    }
    if (sm_id == num_sms - 1) {
        #pragma unroll
        for (int i = thread_id; i < num_next_clean_int; i += num_threads)
            next_clean[i] = 0;
    }
    if (sm_id == num_sms - 2 && warp_id == 0) {
        #pragma unroll
        for (int i = lane_id; i < num_next_clean_node_tokens; i += kWarpSize)
            next_clean_node_tokens[i] = 0;
    }

    // clean node_topk_froward_rank_mask
    if (sm_id == num_sms - 3) {
        #pragma unroll
        for (int i = thread_id; i < nodes_nums * num_max_dispatch_tokens_per_rank; i += num_threads)
            node_topk_froward_rank_mask[i] = 0;
    }

    __threadfence_system();
    grid_barrier(global_atomic_counter, num_sms, true, 0, magic, rank);

    // send token and top-k index to the same rank in in other nodes
    if (sm_id == 0 && warp_id < nodes_nums && local_node != warp_id) {
        const auto dst_rank =
            (warp_id - local_node) * NUM_MAX_NVL_PEERS + rank;
        int peer_record_count = num_tokens;
        if constexpr (kCompact) {
            if (compact_enabled)
                peer_record_count = compact_plan.peer_record_counts[warp_id];
        } else if constexpr (kDenseSkipZero) {
            uint32_t peer_has_demand = 0;
            for (int cta = lane_id; cta < num_sms; cta += kWarpSize)
                peer_has_demand |= static_cast<uint32_t>(ld_volatile_global(
                    reinterpret_cast<volatile int*>(cta_remote_node_masks + cta)))
                    & (1U << warp_id);
            peer_has_demand = warp_reduce_or(peer_has_demand);
            peer_record_count = peer_has_demand != 0 ? num_tokens : 0;
        }
        if (peer_record_count != 0) {
            auto src_ptr = reinterpret_cast<int*>(rdma_x);
            size_t peer_bytes = num_bytes_per_msg_per_rank;
            if constexpr (kCompact) {
                if (compact_enabled) {
                    src_ptr = reinterpret_cast<int*>(
                        compact_peer_slabs + warp_id * max_num_bytes_per_msg_per_rank);
                    peer_bytes = peer_record_count * num_bytes_per_msg +
                        peer_record_count * num_topk *
                        (sizeof(int64_t) + sizeof(float));
                }
            }
            const auto dst_ptr = reinterpret_cast<int*>(
                reinterpret_cast<uint8_t*>(rdma_recv_x) + ori_dispatch_recv_bytes +
                local_node * max_num_bytes_per_msg_per_rank);
            internode_ll_putmem_nbi(
            reinterpret_cast<signed char*>(dst_ptr), reinterpret_cast<signed char*>(src_ptr), num_ranks, dst_rank, warp_id, peer_bytes); // use warp_id qp
        }

        // Waiting for all SMs to finish send token and top-k index to the same rank in in other nodes
        if (lane_id == 0) {
            int64_t* dst_flag_ptr =(rdma_node_recv_flag + local_node);
            const int64_t notify_value =
                peer_record_count != 0 ? -peer_record_count - 1 : -1;
            internode_ll_long_atomic_add_thread(
                dst_flag_ptr, notify_value, num_ranks, dst_rank, warp_id); // use warp_id qp

        }
    }
    // After local token quantification, it can be forwarded to the local node first, achieving overlap between P2P and IB transmission.
    {
        // Process the local node's tokens first.
        {
            const auto node = local_node;
            const auto process_tokens = num_tokens;
            // work items: process_tokens * num_topk
            const int total_work = process_tokens * num_topk;
            const auto rdma_x_topk = topk_idx;
            const auto rdma_x_topk_weights = topk_weights;


            for (int work_idx = sm_id; work_idx < total_work; work_idx += num_sms) {
                const int token_idx = work_idx / num_topk;
                const int topk_slot = work_idx % num_topk;

                const auto rdma_x_src_idx = reinterpret_cast<int*>(
                    reinterpret_cast<uint8_t*>(rdma_x)
                    + token_idx * num_bytes_per_msg);

                auto dst_expert_idx = static_cast<int>(
                    __ldg(rdma_x_topk + token_idx * num_topk + topk_slot));

                if (dst_expert_idx >= local_node_expert_begin_idx && dst_expert_idx <= local_node_expert_end_idx) {
                    if (thread_id == 0) {
                        shared_slot_idx = atomicAdd(atomic_counter_per_expert + dst_expert_idx, 1);
                    }
                    __syncthreads();
                    int slot_idx = shared_slot_idx;

                    const auto dst_rank            = dst_expert_idx / num_local_experts;
                    const auto dst_expert_local_idx = dst_expert_idx % num_local_experts;

                    const auto src_ptr = reinterpret_cast<uint64_t>(rdma_x_src_idx);
                    const auto dst_ptr = reinterpret_cast<uint64_t>(rdma_recv_x)
                        + dst_expert_local_idx * num_ranks * num_max_dispatch_tokens_per_rank * num_bytes_per_msg
                        + rank * num_max_dispatch_tokens_per_rank * num_bytes_per_msg
                        + slot_idx * num_bytes_per_msg;

                    const auto dst_p2p_ptr = dst_rank == rank ? dst_ptr : get_nvl_buffer_p2p_ptr(
                        nvl_buffer_ptrs_shared, dst_rank, low_latency_buffer_idx,
                        send_buffer_stride, recv_buffer_stride,
                        signaling_buffer_bytes_aligned,
                        reinterpret_cast<uint64_t>(rdma_recv_x), dst_ptr);

                    {
                        const auto* src_int4_ptr = reinterpret_cast<const int4*>(src_ptr);
                        auto* dst_int4_ptr = reinterpret_cast<int4*>(dst_p2p_ptr);

                        for (int i = thread_id; i < num_int4_per_msg; i += num_threads) {
                            dst_int4_ptr[i] = src_int4_ptr[i];
                        }

                        if (thread_id == 0) {
                            auto dst_expert_weights =
                                __ldg(rdma_x_topk_weights + token_idx * num_topk + topk_slot);
                            auto* dst_weights_ptr = reinterpret_cast<float*>(reinterpret_cast<int*>(dst_p2p_ptr) + 1);
                            *dst_weights_ptr = dst_expert_weights;
                        }

                        if (thread_id == kWarpSize) {
                            uint32_t* this_node_forward_rank_mask = node_topk_froward_rank_mask + node * num_max_dispatch_tokens_per_rank;
                            const uint32_t bit = 1u << (dst_rank % NUM_MAX_NVL_PEERS);
                            atomicOr(this_node_forward_rank_mask + token_idx, bit);
                        }
                    }
                    // __threadfence_system();
                    __atomic_signal_fence(__ATOMIC_SEQ_CST);
                    __builtin_amdgcn_s_waitcnt(0);
                    __atomic_signal_fence(__ATOMIC_SEQ_CST);
                    asm volatile("s_barrier");
                    if (thread_id == 0)
                        atomic_add_release_global(atomic_finish_counter_per_expert + dst_expert_idx, 1);
                }
            } // work_idx loop
        }
    }

    if (sm_id == num_sms - 1 && warp_id < nodes_nums && local_node != warp_id) {
        if (lane_id == 0) {
            int this_node_tokens = -1;
            while ((this_node_tokens = ld_volatile_global(reinterpret_cast<int*>(rdma_node_recv_flag + warp_id))) == 0){
                __builtin_amdgcn_s_sleep(NUM_WAIT_CYCLES_TIMES_64);
            };

            const int physical_record_count = -this_node_tokens - 1;
            if constexpr (kCompact) {
                if (compact_enabled) {
                    // The compact slab is indexed by [0, physical_count),
                    // whereas all downstream Combine metadata is indexed by
                    // original token id.  Publish them separately.
                    st_na_release(compact_plan.recv_record_counts + warp_id,
                                  physical_record_count);
                    st_na_release(node_tokens + warp_id, num_tokens);
                } else {
                    st_na_release(node_tokens + warp_id, physical_record_count);
                }
            } else {
                st_na_release(node_tokens + warp_id, physical_record_count);
            }
        }
    }
    if (sm_id == num_sms - 2) {
        if (thread_id == 0) {
            *recv_token_unique_counter = 0;
        }
        unsigned int* recv_weights_expert_mask = reinterpret_cast<unsigned int*>(packed_recv_src_info + num_local_experts * num_ranks * num_max_dispatch_tokens_per_rank);
        for (int i = thread_id; i < num_ranks * num_max_dispatch_tokens_per_rank; i += num_threads) {
            recv_weights_expert_mask[i] = 0;
        }
    }
    if (sm_id == num_sms - 3) {
        for (int i = thread_id; i < num_ranks * num_max_dispatch_tokens_per_rank; i += num_threads) {
            recv_token_unique_map[i] = -1;
        }
    }
    if (sm_id == num_sms - 4) {
        for (int i = thread_id; i < num_local_experts; i += num_threads) {
            packed_recv_count[i] = 0;
        }
    }
    __threadfence_system();
    grid_barrier(global_atomic_counter, num_sms * 2, true, 1, magic, rank, num_tokens, num_max_dispatch_tokens_per_rank, num_experts, num_ranks, num_topk, kHidden);
    // Once the rdma_node_recv_flag is received, cross-node tasks begin to be processed.
    // TODO: blocks are split when the number of nodes is too large.
    // For two-node tasks, no splitting is needed.
    {
        // loop node
        for (int node_loop = 0; node_loop < nodes_nums; ++node_loop) {
            const auto node = node_loop;
            if (node == local_node) continue;
            int process_tokens = __ldg(node_tokens + node);
            if constexpr (kCompact) {
                if (compact_enabled)
                    process_tokens = __ldg(compact_plan.recv_record_counts + node);
            }
            // work items: process_tokens * num_topk
            const int total_work = process_tokens * num_topk;
            int expert_offset = (num_local_node_experts) * (node - local_node);
            int rank_offset = NUM_MAX_NVL_PEERS * (node - local_node);
            const auto rdma_x_topk = reinterpret_cast<int64_t*>(reinterpret_cast<uint8_t*>(rdma_recv_x) + ori_dispatch_recv_bytes
                + node * max_num_bytes_per_msg_per_rank
                + process_tokens * num_bytes_per_msg);

            const auto rdma_x_topk_weights = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(rdma_recv_x) + ori_dispatch_recv_bytes
                + node * max_num_bytes_per_msg_per_rank
                + process_tokens * num_bytes_per_msg
                + process_tokens * num_topk * sizeof(int64_t));


            for (int work_idx = sm_id; work_idx < total_work; work_idx += num_sms) {
                const int token_idx = work_idx / num_topk;
                const int topk_slot = work_idx % num_topk;

                const auto rdma_x_src_idx = reinterpret_cast<int*>(reinterpret_cast<uint8_t*>(rdma_recv_x) + ori_dispatch_recv_bytes
                    + node * max_num_bytes_per_msg_per_rank
                    + token_idx * num_bytes_per_msg);

                auto dst_expert_idx = static_cast<int>(__ldg(rdma_x_topk + token_idx * num_topk + topk_slot));

                if (dst_expert_idx >= local_node_expert_begin_idx && dst_expert_idx <= local_node_expert_end_idx) {
                    if (thread_id == 0) {
                        shared_slot_idx = atomicAdd(atomic_counter_per_expert + dst_expert_idx + expert_offset, 1);
                    }
                    __syncthreads();
                    int slot_idx = shared_slot_idx;
                    const auto dst_rank            = dst_expert_idx / num_local_experts;
                    const auto dst_expert_local_idx = dst_expert_idx % num_local_experts;

                    const auto src_ptr = reinterpret_cast<uint64_t>(rdma_x_src_idx);
                    const auto dst_ptr = reinterpret_cast<uint64_t>(rdma_recv_x)
                        + dst_expert_local_idx * num_ranks * num_max_dispatch_tokens_per_rank * num_bytes_per_msg
                        + (rank + rank_offset) * num_max_dispatch_tokens_per_rank * num_bytes_per_msg
                        + slot_idx * num_bytes_per_msg;


                    const auto dst_p2p_ptr = dst_rank == rank ? dst_ptr : get_nvl_buffer_p2p_ptr(
                        nvl_buffer_ptrs_shared, dst_rank, low_latency_buffer_idx,
                        send_buffer_stride, recv_buffer_stride,
                        signaling_buffer_bytes_aligned,
                        reinterpret_cast<uint64_t>(rdma_recv_x), dst_ptr);

                    {
                        const auto* src_int4_ptr = reinterpret_cast<const int4*>(src_ptr);
                        auto* dst_int4_ptr = reinterpret_cast<int4*>(dst_p2p_ptr);

                        for (int i = thread_id; i < num_int4_per_msg; i += num_threads) {
                            dst_int4_ptr[i] = src_int4_ptr[i];
                        }

                        if (thread_id == 0) {
                            auto dst_expert_weights = __ldg(rdma_x_topk_weights + token_idx * num_topk + topk_slot);
                            auto* dst_weights_ptr = reinterpret_cast<float*>(reinterpret_cast<int*>(dst_p2p_ptr) + 1);
                            *dst_weights_ptr = dst_expert_weights;
                        }

                        if (thread_id == kWarpSize) {
                            uint32_t* this_node_forward_rank_mask = node_topk_froward_rank_mask + node * num_max_dispatch_tokens_per_rank;
                            const uint32_t bit = 1u << (dst_rank % NUM_MAX_NVL_PEERS);
                            const int original_token_idx = kCompact
                                ? ld_nc_global(rdma_x_src_idx)
                                : token_idx;
                            EP_DEVICE_ASSERT(
                                original_token_idx >= 0 &&
                                original_token_idx < num_max_dispatch_tokens_per_rank);
                            atomicOr(this_node_forward_rank_mask + original_token_idx, bit);
                        }
                    }
                    // __threadfence_system();
                    __atomic_signal_fence(__ATOMIC_SEQ_CST);
                    __builtin_amdgcn_s_waitcnt(0);
                    __atomic_signal_fence(__ATOMIC_SEQ_CST);
                    asm volatile("s_barrier");
                    if (thread_id == 0)
                        atomic_add_release_global(atomic_finish_counter_per_expert + dst_expert_idx + expert_offset, 1);
                }
            } // work_idx loop
        } // node loop
    }

    if (sm_id >= grouped_sms) return;
    if (warp_id == num_warps - 1) {
        EP_DEVICE_ASSERT(num_sms > 1);
        if (sm_id == 0) {
            syncwarp();
            #pragma unroll
            for (int i = lane_id; i < num_experts; i += kWarpSize)
                atomic_add_release_global(atomic_finish_counter_per_expert + i, FINISHED_SUM_TAG);
        }
        // This SM should be responsible for some destination experts, read `topk_idx` for them
        int expert_count[kNumMaxWarpGroups] = {0};
        // If num_warps / num_topk is not divisible, for example, 288 experts = 64 CUs.
        // Experts counted in the same block will be across nodes.
        // assert ((num_sms / nodes_nums) * num_warp_groups == num_local_node_experts)
        // assert num_local_node_experts % num_warp_groups == 0
        int responsible_expert_static_node = sm_id / (grouped_sms / nodes_nums); // 0 ~ 63 / (64 / 2) = 0 ~ 1 or 0~63 / (64 / 6) = 0 ~ 3
        int expert_offset = (num_local_node_experts) * (responsible_expert_static_node - local_node);
        const auto expert_begin_idx = sm_id * num_warp_groups; // num_warp_groups is 4 or 5
        const auto expert_end_idx = min(expert_begin_idx + num_warp_groups, num_experts);
        int process_tokens = (responsible_expert_static_node == local_node)
            ? num_tokens : __ldg(node_tokens + responsible_expert_static_node);
        if constexpr (kCompact) {
            if (compact_enabled && responsible_expert_static_node != local_node)
                process_tokens = __ldg(compact_plan.recv_record_counts +
                                       responsible_expert_static_node);
        }

        // Per lane count
        const auto rdma_x_topk = responsible_expert_static_node == local_node ? topk_idx : reinterpret_cast<int64_t*>(reinterpret_cast<uint8_t*>(rdma_recv_x) +
                        ori_dispatch_recv_bytes + responsible_expert_static_node * (max_num_bytes_per_msg_per_rank) + process_tokens * num_bytes_per_msg);
        #pragma unroll 8
        for (int i = lane_id; i < process_tokens * num_topk; i += kWarpSize) {
            auto idx = static_cast<int>(__ldg(rdma_x_topk + i));
            if (idx >= local_node_expert_begin_idx and idx <= local_node_expert_end_idx) { // Only count the number of expert tokens sent to this node.
                idx += expert_offset;
                if (idx >= expert_begin_idx and idx < expert_end_idx)
                    expert_count[idx - expert_begin_idx] ++;
            }
        }


        // Warp reduce
        #pragma unroll
        for (int i = expert_begin_idx; i < expert_end_idx; ++ i) {
            auto sum = warp_reduce_sum(expert_count[i - expert_begin_idx]);
            if (lane_id == 0) {
                shared_num_tokens_sent_per_expert[i - expert_begin_idx] = sum;
                atomic_add_release_global(atomic_finish_counter_per_expert + i, FINISHED_SUM_TAG - sum);
            }
        }
    }

    //revert sync_large_warp_counters to 0 for next sync
    __syncthreads();

    if (responsible_expert_idx < num_experts and sub_warp_id == 0 and lane_id == 0) {
        const auto responsible_notify_node = responsible_expert_idx / (num_local_node_experts);
        int expert_offset = (num_local_node_experts) * (responsible_notify_node - local_node);
        int rank_offset =
            NUM_MAX_NVL_PEERS * (responsible_notify_node - local_node);
        const auto dst_rank = (responsible_expert_idx - expert_offset) / num_local_experts;
        const auto dst_expert_local_idx = (responsible_expert_idx - expert_offset) % num_local_experts;
        const auto num_tokens_sent = shared_num_tokens_sent_per_expert[responsible_expert_idx - sm_id * num_warp_groups]; // no need to sub expert_offset

        // Wait local sends issued and send expert counts
        while (ld_volatile_global(atomic_finish_counter_per_expert + responsible_expert_idx) != FINISHED_SUM_TAG * 2) {
            __builtin_amdgcn_s_sleep(NUM_WAIT_CYCLES_TIMES_64);
            // __threadfence();
        }

        auto dst_ptr = reinterpret_cast<uint64_t>(rdma_recv_count + dst_expert_local_idx * num_ranks + rank + rank_offset);
        auto dst_p2p_ptr = dst_rank == rank ? dst_ptr : get_nvl_buffer_p2p_ptr(
            nvl_buffer_ptrs_shared, dst_rank, low_latency_buffer_idx,
            send_buffer_stride, recv_buffer_stride, 0,
            reinterpret_cast<uint64_t>(rdma_recv_count), dst_ptr);

        st_na_release(reinterpret_cast<int *>(dst_p2p_ptr), -num_tokens_sent - 1);


        // Clean workspace for next use
        atomic_counter_per_expert[responsible_expert_idx] = 0;
        atomic_finish_counter_per_expert[responsible_expert_idx] = 0;

    }
    syncwarp();

    if (responsible_expert_idx < num_experts) {
        const auto src_rank = responsible_expert_idx / num_local_experts;
        const auto local_expert_idx = responsible_expert_idx % num_local_experts;
        const auto rdma_recv_x_uint8 = reinterpret_cast<uint8_t*>(rdma_recv_x) +
                local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank * num_bytes_per_msg +
                src_rank * num_max_dispatch_tokens_per_rank * num_bytes_per_msg;
        const auto recv_x_int4 = reinterpret_cast<int4*>(packed_recv_x) +
                local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank * hidden_int4;
        const auto recv_src_info = packed_recv_src_info + local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank;
        unsigned int* recv_weights_expert_mask = reinterpret_cast<unsigned int*>(packed_recv_src_info + num_local_experts * num_ranks * num_max_dispatch_tokens_per_rank);
        const auto recv_range = packed_recv_layout_range + local_expert_idx * num_ranks;

        // Shared between sub-warps in warp groups
        __shared__ int shared_num_recv_tokens[kNumMaxWarpGroups], shared_recv_token_begin_idx[kNumMaxWarpGroups];

        // Wait tokens to arrive
        // NOTES: using sub-warp 1 to overlap with sub-warp 0
        int num_recv_tokens = 0, recv_token_begin_idx = 0;
        EP_DEVICE_ASSERT(num_warps_per_group > 1 and num_warp_groups < 15);
        if (sub_warp_id == 1 and lane_id == 0) {
            while ((num_recv_tokens = ld_volatile_global(reinterpret_cast<int*>(rdma_recv_count + local_expert_idx * num_ranks + src_rank))) == 0){
                __builtin_amdgcn_s_sleep(NUM_WAIT_CYCLES_TIMES_64);
                // __threadfence();
            };
            num_recv_tokens = -num_recv_tokens - 1;
            recv_token_begin_idx = atomicAdd(packed_recv_count + local_expert_idx, num_recv_tokens);
            shared_num_recv_tokens[warp_group_id] = num_recv_tokens;
            shared_recv_token_begin_idx[warp_group_id] = recv_token_begin_idx;
            recv_range[src_rank] = pack2<int, int64_t>(num_recv_tokens, recv_token_begin_idx);
        }
        __threadfence();
        asm volatile("s_barrier");


        num_recv_tokens = shared_num_recv_tokens[warp_group_id];
        recv_token_begin_idx = shared_recv_token_begin_idx[warp_group_id];

        // Copy tokens
        EP_DEVICE_ASSERT(num_scales <= kWarpSize);
        for (int i = sub_warp_id; i < num_recv_tokens; i += num_warps_per_group) {
            // Copy source info
            const auto src_src_idx = reinterpret_cast<int*>(rdma_recv_x_uint8 + i * num_bytes_per_msg);

            if (lane_id == 0) {
                const int recv_src_info_idx = ld_nc_global(src_src_idx);
                const int flat_key = src_rank * num_max_dispatch_tokens_per_rank + recv_src_info_idx;
                const int local_weight = ld_nc_global(reinterpret_cast<int*>(src_src_idx + 1));
                recv_src_info[flat_key] = pack2<int, int64_t>(recv_token_begin_idx + i, local_weight);
                const uint32_t bit = 1u << local_expert_idx;
                atomicOr(recv_weights_expert_mask + flat_key, bit);
                const int node_meta_stride =
                    NUM_MAX_NVL_PEERS * num_max_dispatch_tokens_per_rank;

                const int old = atomicCAS(recv_token_unique_map + flat_key, -1, -2);
                if (old == -1) {
                    const int unique_idx = atomicAdd(recv_token_unique_counter, 1); // Unified storage
                    recv_token_meta[unique_idx] = pack2<int, int64_t>(src_rank, recv_src_info_idx); // low 32 bit is src_rank, high 32 bit is recv_src_info_idx
                    st_na_release(recv_token_unique_map + flat_key, unique_idx);
                }
            }

            syncwarp();

            // Copy data
            // NOTES: only 2 load iterations for 7K hidden with 7 unrolls
            const auto src_data = reinterpret_cast<int4*>(reinterpret_cast<uint8_t*>(src_src_idx) + sizeof(int4));
            const auto dst_data = recv_x_int4 + (recv_token_begin_idx + i) * hidden_int4;
            UNROLLED_WARP_COPY(8, lane_id, hidden_int4, dst_data, src_data, ld_nc_global, st_na_global);

            // Copy scales
            if constexpr (kUseQuant8Bit) {
                const auto num_aligned_scales = ALIGN<int>(kNumScales, sizeof(float) / sizeof(scale_t));
                const auto recv_x_scales = static_cast<scale_t*>(packed_recv_x_scales) +
                        local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank *
                        (kQuantGroupSize == 0 ? 1 : num_aligned_scales);
                const auto src_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(src_data) + hidden_bytes);
                const auto num_elems_per_pack = static_cast<int>(sizeof(packed_t) / sizeof(scale_t));
                const auto token_idx = recv_token_begin_idx + i;
                const auto token_stride = num_elems_per_pack;
                const auto pack_stride = num_ranks * num_max_dispatch_tokens_per_rank * num_elems_per_pack;

                if constexpr(kQuantGroupSize == 0) {
                    if (lane_id == 0)
                        recv_x_scales[token_idx] = ld_nc_global(src_scales);
                } else {
                    if (lane_id < kNumScales) {
                        const auto pack_idx = lane_id / num_elems_per_pack;
                        const auto elem_idx = lane_id % num_elems_per_pack;
                        auto scale = extract_required_scale_format<kUseUE8M0>(ld_nc_global(src_scales + lane_id));
                        recv_x_scales[token_idx * token_stride + pack_idx * pack_stride + elem_idx] = scale;
                    }
                    if (lane_id + kWarpSize < kNumScales) {
                        const auto pack_idx = (lane_id + kWarpSize) / num_elems_per_pack;
                        const auto elem_idx = (lane_id + kWarpSize) % num_elems_per_pack;
                        auto scale = extract_required_scale_format<kUseUE8M0>(ld_nc_global(src_scales + lane_id + kWarpSize));
                        recv_x_scales[token_idx * token_stride + pack_idx * pack_stride + elem_idx] = scale;
                    }
                }
            }
        }
    } else {
        asm volatile("s_barrier");
    }
}

void dispatch_ll_layered_develop(void* packed_recv_x, void* packed_recv_x_scales,
                            int64_t* packed_recv_src_info, float* packed_recv_weight_info, int64_t* packed_recv_layout_range,
                            int* packed_recv_count,
                            int* global_atomic_counter,
                            int*  recv_token_unique_map,      // [num_ranks * num_max_dispatch_tokens_per_rank], init=-1
                            int*  recv_token_unique_counter,
                            int64_t* recv_token_meta,
                            void* rdma_recv_x, int64_t* rdma_recv_count, int64_t* rdma_node_recv_flag, void* rdma_x,
                            const void* x, const int64_t* topk_idx, const float* topk_weights, uint32_t* node_topk_froward_rank_mask, int* node_tokens,
                            int64_t* next_clean, int num_next_clean_int, int64_t* next_clean_node_tokens, int num_next_clean_node_tokens,
                            int num_tokens, int hidden, int num_max_dispatch_tokens_per_rank,
                            int num_topk, int num_experts, int rank, int num_ranks, volatile uint32_t* curr_xdp_reg,
                            void** nvl_buffer_ptrs, int low_latency_buffer_idx, size_t signaling_buffer_bytes_aligned,
              size_t send_buffer_bytes, size_t send_buffer_stride, size_t recv_buffer_stride,
              int quant_type, int quant_group_size, bool fp8_round_scale,
              void* workspace, int num_device_sms, hipStream_t stream,
              int low_latency_route_mode) {

    constexpr int kLayeredOptMinSms = 48;
    constexpr int kLayeredOptMaxSms = 80;
    constexpr int kNumMaxTopK = 16;
    EP_HOST_ASSERT(num_topk > 0 and num_topk <= kNumMaxTopK);
    EP_HOST_ASSERT(quant_type >= 0 && quant_type <= 3);
    EP_HOST_ASSERT(quant_group_size == 0 || quant_group_size == QUANTIZATION_GROUPSIZE);
    EP_HOST_ASSERT(quant_type != 3 || (fp8_round_scale && quant_group_size == QUANTIZATION_GROUPSIZE));
    const auto ll_cfg = get_layered_opt_launch_config(num_experts, num_ranks, num_device_sms,
                                                      kLayeredOptMinSms, kLayeredOptMaxSms, num_topk);
    const auto num_warp_groups = ll_cfg.num_warp_groups;
    const auto num_warps_per_group = ll_cfg.num_warps_per_group;
    const auto num_warps = ll_cfg.num_warps;
    const auto grouped_sms = ll_cfg.num_sms;
    const auto num_sms = num_device_sms;

    // Workspace checks
    auto atomic_counter_per_expert = reinterpret_cast<int*>(workspace);
    auto atomic_finish_counter_per_expert = atomic_counter_per_expert + num_experts;
    EP_HOST_ASSERT(
        (num_experts * 2 + num_sms) * sizeof(int) <= NUM_WORKSPACE_BYTES);
    const bool route_override = low_latency_route_mode >= 0;
    EP_HOST_ASSERT(!route_override || low_latency_route_mode <= 4);
    const char* develop_env = std::getenv("DEEPEP_ENABLE_LL_LAYERED_DEVELOP");
    const bool env_develop = develop_env != nullptr && std::atoi(develop_env) != 0;
    // The public switch enables one layered_develop backend.  The integer is
    // an internal strategy chosen by the calibrated policy; the old per-stage
    // experiment environment variables are intentionally unsupported.
    const int develop_strategy = route_override
        ? low_latency_route_mode
        : (env_develop ? 4 : 1);
    const bool dense_skip_zero = develop_strategy == 2;
    const bool compact_mode = false;
    const bool compact_auto = develop_strategy >= 3;
    const bool compact_plan = compact_auto;
    const bool compact_validate = false;
    if (compact_plan) {
        EP_HOST_ASSERT(quant_group_size == QUANTIZATION_GROUPSIZE);
        EP_HOST_ASSERT(num_tokens <= num_max_dispatch_tokens_per_rank);
        const size_t max_num_bytes_per_msg_per_rank =
            num_max_dispatch_tokens_per_rank *
            (sizeof(int4) + std::max(hidden * sizeof(hip_bfloat16),
             hidden + (hidden / QUANTIZATION_GROUPSIZE) * sizeof(float)) +
             num_topk * sizeof(int64_t) + num_topk * sizeof(float));
        EP_HOST_ASSERT(
            (static_cast<size_t>(num_ranks / NUM_MAX_NVL_PEERS) + 1) *
            max_num_bytes_per_msg_per_rank <= send_buffer_bytes);
        const size_t compact_plan_words =
            2 * static_cast<size_t>(num_experts) + num_sms + 1 +
            num_max_dispatch_tokens_per_rank + 2 * NUM_MAX_NODES +
            NUM_MAX_NODES *
                static_cast<size_t>(num_max_dispatch_tokens_per_rank) +
            1 + sizeof(uint64_t) / sizeof(uint32_t) + 3;
        EP_HOST_ASSERT(compact_plan_words * sizeof(uint32_t) <= NUM_WORKSPACE_BYTES);
        {
            SETUP_LAUNCH_CONFIG(1, 256, stream);
            LAUNCH_KERNEL_NON_COOPERATIVE(
                &cfg, layered_develop_detail::dispatch_ll_layered_develop_plan,
                workspace, topk_idx, num_tokens, num_topk, num_experts, num_sms,
                num_max_dispatch_tokens_per_rank,
                num_ranks / NUM_MAX_NVL_PEERS, rank / NUM_MAX_NVL_PEERS,
                compact_validate, compact_mode, compact_auto);
        }
    }
    constexpr int magic = 0;


#define DISPATCH_LAUNCH_CASE_IMPL(hidden, dense_skip_zero_value, compact_value, adaptive_value) { \
    auto dispatch_func = dispatch_ll_layered_develop<hidden, 0, 0, dense_skip_zero_value, compact_value, adaptive_value>; \
    if (quant_group_size == 0) { \
        switch (quant_type) { \
            case 1: dispatch_func = dispatch_ll_layered_develop<hidden, 1, 0, dense_skip_zero_value, compact_value, adaptive_value>; break; \
            case 2: dispatch_func = dispatch_ll_layered_develop<hidden, 2, 0, dense_skip_zero_value, compact_value, adaptive_value>; break; \
        } \
    } else { \
        switch (quant_type) { \
            case 1: dispatch_func = dispatch_ll_layered_develop<hidden, 1, QUANTIZATION_GROUPSIZE, dense_skip_zero_value, compact_value, adaptive_value>; break; \
            case 2: dispatch_func = dispatch_ll_layered_develop<hidden, 2, QUANTIZATION_GROUPSIZE, dense_skip_zero_value, compact_value, adaptive_value>; break; \
            case 3: dispatch_func = dispatch_ll_layered_develop<hidden, 3, QUANTIZATION_GROUPSIZE, dense_skip_zero_value, compact_value, adaptive_value>; break; \
        } \
    } \
    LAUNCH_KERNEL_NON_COOPERATIVE(&cfg, dispatch_func, \
              packed_recv_x, packed_recv_x_scales, \
              packed_recv_src_info, packed_recv_weight_info, packed_recv_layout_range, \
              packed_recv_count, \
              global_atomic_counter, \
              recv_token_unique_map, \
              recv_token_unique_counter, \
              recv_token_meta, \
              rdma_recv_x, rdma_recv_count, rdma_node_recv_flag, rdma_x, \
              x, topk_idx, topk_weights, node_topk_froward_rank_mask, node_tokens, \
              atomic_counter_per_expert, atomic_finish_counter_per_expert, \
              next_clean, num_next_clean_int, next_clean_node_tokens, num_next_clean_node_tokens, magic,\
              num_tokens, num_max_dispatch_tokens_per_rank, \
              num_topk, num_experts, rank, num_ranks, curr_xdp_reg, \
              nvl_buffer_ptrs, low_latency_buffer_idx, signaling_buffer_bytes_aligned, send_buffer_bytes, send_buffer_stride, recv_buffer_stride, \
              num_warp_groups, num_warps_per_group, grouped_sms, workspace, fp8_round_scale); } break

    SETUP_LAUNCH_CONFIG(num_sms, num_warps * kWarpSize, stream);
#define DISPATCH_LAUNCH_CASE_DENSE(hidden) \
    DISPATCH_LAUNCH_CASE_IMPL(hidden, false, false, false)
#define DISPATCH_LAUNCH_CASE_SKIP_ZERO(hidden) \
    DISPATCH_LAUNCH_CASE_IMPL(hidden, true, false, false)
#define DISPATCH_LAUNCH_CASE_COMPACT(hidden) \
    DISPATCH_LAUNCH_CASE_IMPL(hidden, false, true, false)
#define DISPATCH_LAUNCH_CASE_COMPACT_AUTO(hidden) \
    DISPATCH_LAUNCH_CASE_IMPL(hidden, false, true, true)
    if (compact_mode) {
        SWITCH_HIDDEN(DISPATCH_LAUNCH_CASE_COMPACT);
    } else if (compact_auto) {
        SWITCH_HIDDEN(DISPATCH_LAUNCH_CASE_COMPACT_AUTO);
    } else if (dense_skip_zero) {
        SWITCH_HIDDEN(DISPATCH_LAUNCH_CASE_SKIP_ZERO);
    } else {
        SWITCH_HIDDEN(DISPATCH_LAUNCH_CASE_DENSE);
    }
#undef DISPATCH_LAUNCH_CASE_COMPACT
#undef DISPATCH_LAUNCH_CASE_COMPACT_AUTO
#undef DISPATCH_LAUNCH_CASE_SKIP_ZERO
#undef DISPATCH_LAUNCH_CASE_DENSE
#undef DISPATCH_LAUNCH_CASE_IMPL
}

template <int kHidden, int kNumMaxTopk, int kNumNodes = 0,
          bool kCompactCombine = false>
__global__ __launch_bounds__(1024, 1) void
combine_ll_layered_develop(void* combined_x,
        void* rdma_recv_x, int64_t* rdma_recv_flag, int64_t* rdma_node_recv_flag, void* rdma_send_x,
        const void* x, const int64_t* topk_idx, const float* topk_weights, const uint32_t* node_topk_froward_rank_mask, int* node_tokens,
        const int64_t* src_info, const float* weight_info, const int64_t* layout_range,
        int* global_atomic_counter,
        int*  recv_token_unique_counter,
        int64_t* recv_token_meta,
        int64_t* next_clean, int num_next_clean_int, int64_t* next_clean_node_tokens, int num_next_clean_node_tokens, int magic,
        int* atomic_clean_flag,
        int* atomic_counter_per_node,
        int num_combined_tokens, int hidden, int num_topk,
        int num_max_dispatch_tokens_per_rank,
        int num_experts, int rank, int num_ranks, volatile uint32_t* curr_xdp_reg,
        void** nvl_buffer_ptrs, int low_latency_buffer_idx, size_t signaling_buffer_bytes_aligned,
        size_t send_buffer_bytes, size_t send_buffer_stride, size_t recv_buffer_stride,
        int num_warp_groups, int num_warps_per_group) {

    const auto sm_id = static_cast<int>(blockIdx.x);
    const auto num_sms = static_cast<int>(gridDim.x);
    const auto thread_id = static_cast<int>(threadIdx.x);
    const auto num_threads = static_cast<int>(blockDim.x);
    const auto warp_id = thread_id / kWarpSize, lane_id = get_lane_id();
    const auto num_local_experts = num_experts / num_ranks;
    EP_STATIC_ASSERT(
        kNumNodes == 0 || kNumNodes == 2 || kNumNodes == 4,
        "Unsupported compile-time node count");
    const auto nodes_nums =
        kNumNodes == 0 ? num_ranks / NUM_MAX_NVL_PEERS : kNumNodes;
    const auto local_node = rank / NUM_MAX_NVL_PEERS;
    const auto num_local_node_experts = num_experts / nodes_nums;
    __shared__ uint32_t shared_mask_rank;
    __shared__ uint64_t nvl_buffer_ptrs_shared[2 * NUM_MAX_NVL_PEERS];
    if (thread_id < 2 * NUM_MAX_NVL_PEERS)
        nvl_buffer_ptrs_shared[thread_id] = reinterpret_cast<uint64_t>(nvl_buffer_ptrs[thread_id]);
    // __syncthreads();

    // Data type staffs
    constexpr int kNumElemsPerInt4 = sizeof(int4) / sizeof(hip_bfloat16);
    const size_t hidden_bf16_int4 = kHidden / kNumElemsPerInt4;

    // Message package
    // BF16 mode: always use BF16 for hidden data (ignoring the extra flag slot)
    constexpr size_t num_bytes_per_slot = kHidden * sizeof(hip_bfloat16);
    EP_STATIC_ASSERT(num_bytes_per_slot % sizeof(int4) == 0, "Invalid vectorization");

    constexpr size_t combine_compact_record_bytes = num_bytes_per_slot;
    size_t combine_recv_buffer_bytes_per_rank = nodes_nums * num_max_dispatch_tokens_per_rank *
        (kCompactCombine ? combine_compact_record_bytes : num_bytes_per_slot);
    const auto ori_combine_send_bytes = num_ranks * num_max_dispatch_tokens_per_rank * num_bytes_per_slot;
    const auto rdma_send_x_vec = reinterpret_cast<uint8_t*>(rdma_send_x); // Only save data from the local node.
    const auto rdma_recv_x_vec = reinterpret_cast<uint8_t*>(rdma_recv_x);

    const int remote_node_count = max(nodes_nums - 1, 0);
    const int local_low_rank = local_node * NUM_MAX_NVL_PEERS;
    const int local_high_rank = (local_node + 1) * NUM_MAX_NVL_PEERS;
    // First, store the local tokens in their corresponding weighted locations.
    {
        const int all_loop_token_nums = __ldg(recv_token_unique_counter); // Thread 0 reads data and saves it using LDS.
        for (int token_local_idx = sm_id; token_local_idx < all_loop_token_nums; token_local_idx += num_sms)
        {
            // TODO: Thread 0 reads data and saves it using LDS.
            const int64_t meta        = recv_token_meta[token_local_idx];
            const int  dst_rank    = static_cast<int>(meta & 0xffffffff);
            const int  token_src_idx = static_cast<int>(meta >> 32);
            const int  flat_idx           = dst_rank * num_max_dispatch_tokens_per_rank + token_src_idx;
            const unsigned int* weights_expert_mask = reinterpret_cast<const unsigned int*>(src_info + num_local_experts * num_ranks * num_max_dispatch_tokens_per_rank);
            const unsigned int  expert_mask = __ldg(weights_expert_mask + flat_idx);
            // expert_mask cannot be 0 because the tokens being iterated over have already been filtered.
            // if (expert_mask == 0) continue;

            for (int hidden_idx = thread_id; hidden_idx < hidden_bf16_int4; hidden_idx += num_threads) {
                float combined_values[kNumElemsPerInt4] = {0.0f};
                #pragma unroll
                for (int j = 0; j < num_local_experts; ++j) {
                    if (expert_mask & (1u << j)) {
                        // weight_info and src_info can be concatenated.
                        const int64_t idx_weight = __ldg(src_info + j * num_ranks * num_max_dispatch_tokens_per_rank + flat_idx);
                        const int pack_recv_src_idx = static_cast<int>(idx_weight & 0xffffffff);
                        const int weight_int = static_cast<int>(idx_weight >> 32);
                        const float weight = *(reinterpret_cast<const float*>(&weight_int));
                        const auto local_x = reinterpret_cast<const int4*>(x) +
                            j * num_ranks * num_max_dispatch_tokens_per_rank * hidden_bf16_int4;
                        const auto src_buffer_row = local_x + pack_recv_src_idx * hidden_bf16_int4;
                        auto x_vec = ld_nc_global(src_buffer_row + hidden_idx);
                        const auto x_bf16 = reinterpret_cast<hip_bfloat16*>(&x_vec);
                        #pragma unroll
                        for (int k = 0; k < kNumElemsPerInt4; ++k)
                            combined_values[k] += static_cast<float>(x_bf16[k]) * weight;
                    }
                }
                // If `expert_mask` is 0, the following code is unnecessary, but it won't affect correctness.
                // expert_mask cannot be 0 because the tokens being iterated over have already been filtered.
                auto combined_bf16 = reinterpret_cast<hip_bfloat16*>(combined_values);
                #pragma unroll
                for (int k = 0; k < kNumElemsPerInt4; ++k)
                    combined_bf16[k] = static_cast<hip_bfloat16>(combined_values[k]);

                const int4 combined_int4 = *reinterpret_cast<int4*>(combined_values);

                auto rdma_buffer_row = reinterpret_cast<int4*>(reinterpret_cast<uint8_t*>(rdma_send_x_vec) + (dst_rank * num_max_dispatch_tokens_per_rank + token_src_idx) * num_bytes_per_slot);
                rdma_buffer_row[hidden_idx] = combined_int4;
            }
        }
    }
    if (sm_id == num_sms - 1) {
        for (int i = thread_id; i < nodes_nums; i += num_threads) {
            atomic_counter_per_node[i] = 0;
        }
    }
    if (sm_id == num_sms - 2 && warp_id == 0) {
        #pragma unroll
        for (int i = lane_id; i < num_next_clean_node_tokens; i += kWarpSize)
            next_clean_node_tokens[i] = 0;
    }
    if (sm_id == num_sms - 3) {
        #pragma unroll
        for (int i = thread_id; i < num_next_clean_int; i += num_threads)
            next_clean[i] = 0;
    }
    __threadfence_system();
    grid_barrier(global_atomic_counter, num_sms, false, 0, magic, rank);
    // P2P read reads data for all ranks it is responsible for: rank and peer rank of all nodes
    if (sm_id == 0 && warp_id < NUM_MAX_NVL_PEERS && lane_id == 0 &&
        warp_id != (rank % NUM_MAX_NVL_PEERS)) {
        // It is responsible for notifying dst_rank on this node that the local `dst_rank` data (in rdma send) is ready.
        const auto dst_rank = local_node * NUM_MAX_NVL_PEERS + warp_id;
        auto dst_ptr = reinterpret_cast<uint64_t>(rdma_recv_flag + rank);
        auto dst_p2p_ptr = get_nvl_buffer_p2p_ptr(
            nvl_buffer_ptrs_shared, dst_rank, low_latency_buffer_idx,
            send_buffer_stride, recv_buffer_stride, 0,
            reinterpret_cast<uint64_t>(rdma_recv_flag), dst_ptr);
        st_na_release(reinterpret_cast<int*>(dst_p2p_ptr), 1);

        // It waits for `dst_rank` to prepare data to be sent to the local rank.
        while (ld_volatile_global(reinterpret_cast<int*>(rdma_recv_flag + dst_rank)) == 0) {
            __builtin_amdgcn_s_sleep(NUM_WAIT_CYCLES_TIMES_64);
        }

    }
    __threadfence_system();
    grid_barrier(global_atomic_counter, 2 * num_sms, false, 1, magic, rank);

    // All CUs process the cross-node tokens first, initiating IB transmissions in advance,
    // and then processing the intra-node implementations to address the overlap between P2P and IB transmissions.
    {
        const int inter_block_id = sm_id;
        const int base_blocks_per_remote = num_sms / remote_node_count;
        const int extra_blocks = num_sms % remote_node_count;
        int remote_node = -1;
        int inter_block_rank = 0;
        int inter_blocks_for_node = 0;
        int remote_prefix = 0;
        for (int remote_slot = 0; remote_slot < remote_node_count; ++remote_slot) {
            const int blocks_for_slot =
                base_blocks_per_remote + (remote_slot < extra_blocks ? 1 : 0);
            if (inter_block_id < remote_prefix + blocks_for_slot) {
                remote_node =
                    remote_slot >= local_node ? remote_slot + 1 : remote_slot;
                inter_block_rank = inter_block_id - remote_prefix;
                inter_blocks_for_node = blocks_for_slot;
                break;
            }
            remote_prefix += blocks_for_slot;
        }
        int process_tokens = __ldg(node_tokens + remote_node);
        if constexpr (kCompactCombine)
            process_tokens = num_combined_tokens;
        for (int token_idx = inter_block_rank; token_idx < process_tokens; token_idx += inter_blocks_for_node) { // 0~128 loop
            {
                const int loop_node = remote_node;
                const int responsible_rank =
                    (loop_node - local_node) * NUM_MAX_NVL_PEERS + rank;
                const uint32_t* responsible_node_topk_froward_rank_mask = (node_topk_froward_rank_mask + loop_node * num_max_dispatch_tokens_per_rank);
                if (thread_id == 0) {
                    shared_mask_rank = __ldg(
                        responsible_node_topk_froward_rank_mask + token_idx);
                }
                __syncthreads();
                uint32_t mask_rank = shared_mask_rank;
                if (mask_rank == 0) continue;
                int compact_slot = token_idx;
                if constexpr (kCompactCombine) {
                    const auto compact_plan =
                        layered_develop_detail::combine_compact_plan_view(
                            reinterpret_cast<void*>(atomic_clean_flag),
                            num_max_dispatch_tokens_per_rank);
                    compact_slot = __ldg(compact_plan.token_node_slots +
                                         loop_node *
                                             num_max_dispatch_tokens_per_rank +
                                         token_idx);
                    EP_DEVICE_ASSERT(compact_slot >= 0 &&
                                     compact_slot <
                                         num_max_dispatch_tokens_per_rank);
                }
                for (int hidden_idx = thread_id; hidden_idx < hidden_bf16_int4; hidden_idx += num_threads) {
                    float combined_values[kNumElemsPerInt4] = {0.0f};
                    const uint64_t rdma_buffer_row_ptr = reinterpret_cast<uint64_t>(
                        reinterpret_cast<uint8_t*>(rdma_send_x_vec) +
                        (responsible_rank * num_max_dispatch_tokens_per_rank + token_idx) *
                        num_bytes_per_slot);
                    if constexpr (kNumNodes == 2) {
                    #pragma unroll
                    for (int i = 0; i < NUM_MAX_NVL_PEERS; ++ i) {
                        if (!(mask_rank & (1U << i))) continue;
                        const int dst_rank = local_low_rank + i;
                        auto read_dst_p2p_ptr = dst_rank == rank ? rdma_buffer_row_ptr : get_nvl_buffer_p2p_ptr(
                            nvl_buffer_ptrs_shared, dst_rank, low_latency_buffer_idx,
                            send_buffer_stride, recv_buffer_stride, 0,
                            reinterpret_cast<uint64_t>(rdma_send_x), rdma_buffer_row_ptr, true);
                        auto rdma_buffer_row = reinterpret_cast<int4*>(read_dst_p2p_ptr);
                        auto x_vec = ld_nc_global(rdma_buffer_row + hidden_idx);
                        const auto x_bf16 = reinterpret_cast<hip_bfloat16*>(&x_vec);

                        #pragma unroll
                        for (int j = 0; j < kNumElemsPerInt4; ++ j)
                            combined_values[j] += static_cast<float>(x_bf16[j]);
                    }
                    } else {
                    uint32_t remaining_mask = mask_rank;
                    while (remaining_mask != 0) {
                        const int i = __builtin_ctz(remaining_mask);
                        remaining_mask &= remaining_mask - 1;
                        const int dst_rank = local_low_rank + i;
                        auto read_dst_p2p_ptr = dst_rank == rank ? rdma_buffer_row_ptr : get_nvl_buffer_p2p_ptr(
                            nvl_buffer_ptrs_shared, dst_rank, low_latency_buffer_idx,
                            send_buffer_stride, recv_buffer_stride, 0,
                            reinterpret_cast<uint64_t>(rdma_send_x), rdma_buffer_row_ptr, true);
                        auto rdma_buffer_row = reinterpret_cast<int4*>(read_dst_p2p_ptr);
                        auto x_vec = ld_nc_global(rdma_buffer_row + hidden_idx);
                        const auto x_bf16 = reinterpret_cast<hip_bfloat16*>(&x_vec);

                        #pragma unroll
                        for (int j = 0; j < kNumElemsPerInt4; ++ j)
                            combined_values[j] += static_cast<float>(x_bf16[j]);
                    }
                    }

                    auto combined_bf16 = reinterpret_cast<hip_bfloat16*>(combined_values);
                    #pragma unroll
                    for (int k = 0; k < kNumElemsPerInt4; ++k)
                        combined_bf16[k] = static_cast<hip_bfloat16>(combined_values[k]);
                    const int4 combined_int4 = *reinterpret_cast<int4*>(combined_values);
                    auto rdma_buffer_row = reinterpret_cast<int4*>(
                        reinterpret_cast<uint8_t*>(rdma_send_x_vec) +
                        ori_combine_send_bytes +
                        (kCompactCombine
                            ? loop_node * num_max_dispatch_tokens_per_rank *
                                  combine_compact_record_bytes +
                                  compact_slot * combine_compact_record_bytes
                            : (loop_node * num_max_dispatch_tokens_per_rank +
                               token_idx) * num_bytes_per_slot));
                    rdma_buffer_row[hidden_idx] = combined_int4;

                }
            }
        }
        __threadfence_system();
        grid_barrier(atomic_counter_per_node + remote_node,
                     inter_blocks_for_node, false, 2, magic, rank
                     );
        // All ranks on this node are responsible for ensuring that data sent
        // to this rank and its peers with the same ID is ready.
        if (inter_block_rank == 0 && warp_id == 0) {
            const auto dst_rank =
                (remote_node - local_node) * NUM_MAX_NVL_PEERS + rank;
            int records_to_send = process_tokens;
            size_t send_record_bytes = num_bytes_per_slot;
            size_t src_offset = ori_combine_send_bytes +
                remote_node * num_max_dispatch_tokens_per_rank *
                    num_bytes_per_slot;
            size_t dst_offset = local_node * num_max_dispatch_tokens_per_rank *
                num_bytes_per_slot;
            if constexpr (kCompactCombine) {
                const auto compact_plan =
                    layered_develop_detail::combine_compact_plan_view(
                        reinterpret_cast<void*>(atomic_clean_flag),
                        num_max_dispatch_tokens_per_rank);
                records_to_send = __ldg(
                    compact_plan.peer_record_counts + remote_node);
                send_record_bytes = combine_compact_record_bytes;
                src_offset = ori_combine_send_bytes +
                    remote_node * num_max_dispatch_tokens_per_rank *
                        combine_compact_record_bytes;
                dst_offset = local_node * num_max_dispatch_tokens_per_rank *
                    combine_compact_record_bytes;
            }
            const auto src_ptr = reinterpret_cast<int*>(
                reinterpret_cast<uint8_t*>(rdma_send_x_vec) + src_offset);
            const auto dst_ptr = reinterpret_cast<int*>(
                reinterpret_cast<uint8_t*>(rdma_recv_x_vec) + dst_offset);

            internode_ll_putmem_nbi(
            reinterpret_cast<signed char*>(dst_ptr), reinterpret_cast<signed char*>(src_ptr), num_ranks, dst_rank, remote_node, records_to_send * send_record_bytes); // use remote_node qp

            // Notify the peer node of the same rank
            int64_t* dst_flag_ptr =(rdma_node_recv_flag + local_node);
            if (lane_id == 0) {
                internode_ll_long_atomic_add_thread(dst_flag_ptr, 1, num_ranks, dst_rank, remote_node); // use remote_node qp
            }
        }
    }
    // After all CUs have processed the cross-node tokens, they then process the intra-node tokens.
    {
        // P2P read reads data for all ranks it is responsible for: rank and peer rank of all nodes
        // Iterates through the local rank and all peer ranks, then iterates through all ranks of the local node and sums them directly.
        int reverse_sm_id = num_sms - 1 - sm_id;
        for (int token_idx = reverse_sm_id; token_idx < num_combined_tokens; token_idx += num_sms) {

            {
                const int loop_node = local_node;
                const int responsible_rank = rank;
                const uint32_t* responsible_node_topk_froward_rank_mask = (node_topk_froward_rank_mask + loop_node * num_max_dispatch_tokens_per_rank);
                if (thread_id == 0) {
                    shared_mask_rank = __ldg(
                        responsible_node_topk_froward_rank_mask + token_idx);
                }
                __syncthreads();
                uint32_t mask_rank = shared_mask_rank;
                if (mask_rank == 0) continue;
                const uint64_t rdma_buffer_row_ptr = reinterpret_cast<uint64_t>(
                    reinterpret_cast<uint8_t*>(rdma_send_x_vec) +
                    (responsible_rank * num_max_dispatch_tokens_per_rank + token_idx) *
                    num_bytes_per_slot);
                for (int hidden_idx = thread_id; hidden_idx < hidden_bf16_int4; hidden_idx += num_threads) {
                    float combined_values[kNumElemsPerInt4] = {0.0f};
                    if constexpr (kNumNodes == 2) {
                    #pragma unroll
                    for (int i = 0; i < NUM_MAX_NVL_PEERS; ++ i) {
                        if (!(mask_rank & (1U << i))) continue;
                        const int dst_rank = local_low_rank + i;
                        auto read_dst_p2p_ptr = dst_rank == rank ? rdma_buffer_row_ptr : get_nvl_buffer_p2p_ptr(
                            nvl_buffer_ptrs_shared, dst_rank, low_latency_buffer_idx,
                            send_buffer_stride, recv_buffer_stride, 0,
                            reinterpret_cast<uint64_t>(rdma_send_x), rdma_buffer_row_ptr, true);
                        auto rdma_buffer_row = reinterpret_cast<int4*>(read_dst_p2p_ptr);
                        auto x_vec = ld_nc_global(rdma_buffer_row + hidden_idx);
                        const auto x_bf16 = reinterpret_cast<hip_bfloat16*>(&x_vec);

                        #pragma unroll
                        for (int j = 0; j < kNumElemsPerInt4; ++ j)
                            combined_values[j] += static_cast<float>(x_bf16[j]);
                    }
                    } else {
                    uint32_t remaining_mask = mask_rank;
                    while (remaining_mask != 0) {
                        const int i = __builtin_ctz(remaining_mask);
                        remaining_mask &= remaining_mask - 1;
                        const int dst_rank = local_low_rank + i;
                        auto read_dst_p2p_ptr = dst_rank == rank ? rdma_buffer_row_ptr : get_nvl_buffer_p2p_ptr(
                            nvl_buffer_ptrs_shared, dst_rank, low_latency_buffer_idx,
                            send_buffer_stride, recv_buffer_stride, 0,
                            reinterpret_cast<uint64_t>(rdma_send_x), rdma_buffer_row_ptr, true);
                        auto rdma_buffer_row = reinterpret_cast<int4*>(read_dst_p2p_ptr);
                        auto x_vec = ld_nc_global(rdma_buffer_row + hidden_idx);
                        const auto x_bf16 = reinterpret_cast<hip_bfloat16*>(&x_vec);

                        #pragma unroll

                        for (int j = 0; j < kNumElemsPerInt4; ++ j)
                            combined_values[j] += static_cast<float>(x_bf16[j]);
                    }
                    }

                    auto combined_bf16 = reinterpret_cast<hip_bfloat16*>(combined_values);
                    #pragma unroll
                    for (int k = 0; k < kNumElemsPerInt4; ++k)
                        combined_bf16[k] = static_cast<hip_bfloat16>(combined_values[k]);
                    const int4 combined_int4 = *reinterpret_cast<int4*>(combined_values);
                    auto rdma_buffer_row = reinterpret_cast<int4*>(
                        reinterpret_cast<uint8_t*>(rdma_recv_x_vec) +
                        (kCompactCombine
                            ? local_node * num_max_dispatch_tokens_per_rank *
                                  combine_compact_record_bytes +
                                  token_idx * combine_compact_record_bytes
                            : (local_node * num_max_dispatch_tokens_per_rank +
                               token_idx) * num_bytes_per_slot));
                    rdma_buffer_row[hidden_idx] = combined_int4;

                }
            }
        }
    }
    if (sm_id == 0 && warp_id < nodes_nums && local_node != warp_id) {
        if (lane_id == 0) {
            while ((ld_volatile_global(
                        reinterpret_cast<int*>(rdma_node_recv_flag + warp_id))) == 0) {
                __builtin_amdgcn_s_sleep(NUM_WAIT_CYCLES_TIMES_64);
            };
        }
    }
    __threadfence_system();
    grid_barrier(global_atomic_counter, 3 * num_sms, false, 3, magic, rank);

    // Reduce tokens with FP8 cast
    EP_DEVICE_ASSERT(num_topk <= kWarpSize);
    EP_STATIC_ASSERT(kHidden % (kWarpSize * kNumElemsPerInt4) == 0, "Invalid vectorization");
    // The local rdma_recv_x already contains weighted data sent from all nodes.
    for (int token_idx = sm_id; token_idx < num_combined_tokens; token_idx += num_sms) {
        for (int hidden_idx = thread_id; hidden_idx < hidden_bf16_int4; hidden_idx += num_threads) {
            // Iterate through all received node data and sum it directly.
            float combined_values[kNumElemsPerInt4] = {0.0f};
            uint mask_node = 0;
            #pragma unroll
            for (int i = 0; i < num_topk; ++i) {
                auto reg_topk_idx =
                    static_cast<int>(__ldg(topk_idx + token_idx * num_topk + i));
                if (reg_topk_idx < 0)
                    continue;
                const int dst_node = reg_topk_idx / num_local_node_experts;
                if (mask_node & (1 << dst_node))
                    continue;
                mask_node |= 1 << dst_node;

                int compact_receive_slot = token_idx;
                if constexpr (kCompactCombine) {
                    if (dst_node != local_node) {
                        const auto compact_plan =
                            layered_develop_detail::combine_compact_plan_view(
                                reinterpret_cast<void*>(atomic_clean_flag),
                                num_max_dispatch_tokens_per_rank);
                        compact_receive_slot = __ldg(
                            compact_plan.incoming_node_slots +
                            dst_node * num_max_dispatch_tokens_per_rank +
                            token_idx);
                        EP_DEVICE_ASSERT(
                            compact_receive_slot >= 0 &&
                            compact_receive_slot <
                                num_max_dispatch_tokens_per_rank);
                    }
                }
                const int4* rdma_buffer_row = reinterpret_cast<const int4*>(
                    reinterpret_cast<uint8_t*>(rdma_recv_x) +
                    (kCompactCombine
                        ? dst_node * num_max_dispatch_tokens_per_rank *
                              combine_compact_record_bytes +
                              compact_receive_slot * combine_compact_record_bytes
                        : (dst_node * num_max_dispatch_tokens_per_rank +
                           token_idx) * num_bytes_per_slot));
                auto x_vec = ld_nc_global((rdma_buffer_row) + hidden_idx);
                const auto x_bf16 = reinterpret_cast<hip_bfloat16*>(&x_vec);
                #pragma unroll
                for (int j = 0; j < kNumElemsPerInt4; ++j)
                    combined_values[j] += static_cast<float>(x_bf16[j]);
            }


            // Write results
            int4& combined_int4 = *reinterpret_cast<int4*>(combined_values);
            auto combined_bf16 = reinterpret_cast<hip_bfloat16*>(&combined_values);
            #pragma unroll
            for (int j = 0; j < kNumElemsPerInt4; ++j)
                combined_bf16[j] = static_cast<hip_bfloat16>(combined_values[j]);
            (reinterpret_cast<int4*>(combined_x) + token_idx * hidden_bf16_int4)[hidden_idx] = combined_int4;
        }
    }
}

void combine_ll_layered_develop(void* combined_x,
                            void* rdma_recv_x, int64_t* rdma_recv_flag, int64_t* rdma_node_recv_flag, void* rdma_send_x,
                            const void* x, const int64_t* topk_idx, const float* topk_weights, const uint32_t* node_topk_froward_rank_mask, int* node_tokens,
                            const int64_t* src_info, const float* weight_info, int* recv_token_unique_counter, int64_t* recv_token_meta,
                            const int64_t* layout_range,
                            int* global_atomic_counter, int* atomic_counter_per_node,
                            int64_t* next_clean, int num_next_clean_int, int64_t* next_clean_node_tokens, int num_next_clean_node_tokens,
                            int num_combined_tokens, int hidden, int num_max_dispatch_tokens_per_rank,
                            int num_topk, int num_experts, int rank, int num_ranks, volatile uint32_t* curr_xdp_reg,
                            void** nvl_buffer_ptrs, int low_latency_buffer_idx, size_t signaling_buffer_bytes_aligned,
                            size_t send_buffer_bytes, size_t send_buffer_stride, size_t recv_buffer_stride,
                            void* workspace, int num_device_sms, int num_sms, hipStream_t stream,
                            int low_latency_route_mode) {

    constexpr int kNumMaxTopk = 16;
    // Check workspace
    auto atomic_clean_flag = reinterpret_cast<int*>(workspace);
    EP_HOST_ASSERT((1 + num_experts) * sizeof(int) <= NUM_WORKSPACE_BYTES);
    // EP_HOST_ASSERT(sizeof(int) <= NUM_WORKSPACE_BYTES);
    EP_HOST_ASSERT(num_topk > 0 and num_topk <= kNumMaxTopk);
    const bool route_override = low_latency_route_mode >= 0;
    EP_HOST_ASSERT(!route_override || low_latency_route_mode <= 4);
    const char* develop_env = std::getenv("DEEPEP_ENABLE_LL_LAYERED_DEVELOP");
    const bool env_develop = develop_env != nullptr && std::atoi(develop_env) != 0;
    const int develop_strategy = route_override
        ? low_latency_route_mode
        : (env_develop ? 4 : 1);
    const bool combine_compact_data = develop_strategy == 4;
    const bool combine_compact_plan = combine_compact_data;
    const bool combine_compact_validate = false;
    const int combine_nodes = num_ranks / NUM_MAX_NVL_PEERS;
    if (combine_compact_plan) {
        EP_HOST_ASSERT(combine_nodes > 0 && combine_nodes <= NUM_MAX_NODES);
        EP_HOST_ASSERT(num_combined_tokens >= 0 &&
                       num_combined_tokens <= num_max_dispatch_tokens_per_rank);
        const size_t plan_bytes = layered_develop_detail::combine_compact_plan_bytes(
            num_max_dispatch_tokens_per_rank);
        // The plan sits at the workspace tail and is disjoint from Dispatch's
        // front workspace.
        EP_HOST_ASSERT((1 + static_cast<size_t>(num_experts)) * sizeof(int) +
                       plan_bytes <= NUM_WORKSPACE_BYTES);
        const uint32_t record_stride = static_cast<uint32_t>(
            static_cast<size_t>(hidden) * sizeof(hip_bfloat16));
        SETUP_LAUNCH_CONFIG(1, 256, stream);
        if (combine_compact_validate) {
            LAUNCH_KERNEL_NON_COOPERATIVE(
                &cfg, layered_develop_detail::combine_ll_layered_develop_plan,
                workspace, node_topk_froward_rank_mask, topk_idx, num_topk,
                num_experts, num_combined_tokens,
                num_max_dispatch_tokens_per_rank, combine_nodes,
                rank / NUM_MAX_NVL_PEERS,
                record_stride, true);
        } else {
            LAUNCH_KERNEL_NON_COOPERATIVE(
                &cfg,
                layered_develop_detail::combine_ll_layered_develop_plan_release,
                workspace, node_topk_froward_rank_mask, topk_idx, num_topk,
                num_experts, num_combined_tokens,
                num_max_dispatch_tokens_per_rank, combine_nodes,
                rank / NUM_MAX_NVL_PEERS);
        }
    }
    int num_warp_groups = 4, num_warps_per_group = 4, num_warps = 16;
    // In combine mode, there is no need to split warp groups; all available CUs are used.
    num_sms = num_device_sms;

    constexpr int magic = 0;


    #define COMBINE_LAUNCH_CASE_NODES(hidden, num_nodes, compact_combine) { \
    auto combine_func = \
        combine_ll_layered_develop<hidden, kNumMaxTopk, num_nodes, compact_combine>; \
    LAUNCH_KERNEL_NON_COOPERATIVE(&cfg, combine_func, \
        combined_x, \
        rdma_recv_x, rdma_recv_flag, rdma_node_recv_flag, rdma_send_x, \
        x, topk_idx, topk_weights, node_topk_froward_rank_mask, node_tokens, src_info, weight_info, layout_range, \
        global_atomic_counter, \
        recv_token_unique_counter, \
        recv_token_meta, \
        next_clean, num_next_clean_int, next_clean_node_tokens, num_next_clean_node_tokens, magic,\
        atomic_clean_flag, \
        atomic_counter_per_node, \
        num_combined_tokens, hidden, num_topk, \
        num_max_dispatch_tokens_per_rank, \
        num_experts, rank, num_ranks, curr_xdp_reg, \
        nvl_buffer_ptrs, low_latency_buffer_idx, signaling_buffer_bytes_aligned, send_buffer_bytes, send_buffer_stride, recv_buffer_stride, \
        num_warp_groups, num_warps_per_group); } break

    #define COMBINE_LAUNCH_CASE_2N_DENSE(hidden) \
        COMBINE_LAUNCH_CASE_NODES(hidden, 2, false)
    #define COMBINE_LAUNCH_CASE_4N_DENSE(hidden) \
        COMBINE_LAUNCH_CASE_NODES(hidden, 4, false)
    #define COMBINE_LAUNCH_CASE_GENERIC_DENSE(hidden) \
        COMBINE_LAUNCH_CASE_NODES(hidden, 0, false)
    #define COMBINE_LAUNCH_CASE_2N_COMPACT(hidden) \
        COMBINE_LAUNCH_CASE_NODES(hidden, 2, true)
    #define COMBINE_LAUNCH_CASE_4N_COMPACT(hidden) \
        COMBINE_LAUNCH_CASE_NODES(hidden, 4, true)
    #define COMBINE_LAUNCH_CASE_GENERIC_COMPACT(hidden) \
        COMBINE_LAUNCH_CASE_NODES(hidden, 0, true)

    SETUP_LAUNCH_CONFIG(num_sms, num_warps * kWarpSize, stream);
    const int num_nodes = num_ranks / NUM_MAX_NVL_PEERS;
    if (num_nodes == 2) {
        if (combine_compact_data) {
            SWITCH_HIDDEN(COMBINE_LAUNCH_CASE_2N_COMPACT);
        } else {
            SWITCH_HIDDEN(COMBINE_LAUNCH_CASE_2N_DENSE);
        }
    } else if (num_nodes == 4) {
        if (combine_compact_data) {
            SWITCH_HIDDEN(COMBINE_LAUNCH_CASE_4N_COMPACT);
        } else {
            SWITCH_HIDDEN(COMBINE_LAUNCH_CASE_4N_DENSE);
        }
    } else {
        if (combine_compact_data) {
            SWITCH_HIDDEN(COMBINE_LAUNCH_CASE_GENERIC_COMPACT);
        } else {
            SWITCH_HIDDEN(COMBINE_LAUNCH_CASE_GENERIC_DENSE);
        }
    }
    #undef COMBINE_LAUNCH_CASE_GENERIC_COMPACT
    #undef COMBINE_LAUNCH_CASE_4N_COMPACT
    #undef COMBINE_LAUNCH_CASE_2N_COMPACT
    #undef COMBINE_LAUNCH_CASE_GENERIC_DENSE
    #undef COMBINE_LAUNCH_CASE_4N_DENSE
    #undef COMBINE_LAUNCH_CASE_2N_DENSE
    #undef COMBINE_LAUNCH_CASE_NODES

    if (combine_compact_validate) {
        // This readback is a validation-only terminal observation.  It is
        // never reached in the release path and never feeds a route decision.
        static int combine_compact_validate_call = 0;
        const int validate_call = ++combine_compact_validate_call;
        if (validate_call == 1 || validate_call == 100) {
            CUDA_CHECK(hipStreamSynchronize(stream));
            const auto plan = layered_develop_detail::combine_compact_plan_view(
                workspace, num_max_dispatch_tokens_per_rank);
            uint32_t front_canary = 0;
            uint32_t back_canary = 0;
            uint32_t invariant_errors = 0;
            uint32_t record_stride = 0;
            uint32_t total_records = 0;
            uint32_t incoming_total_records = 0;
            uint64_t checksum = 0;
            uint64_t incoming_checksum = 0;
            int peer_record_counts[NUM_MAX_NODES] = {};
            int incoming_record_counts[NUM_MAX_NODES] = {};
            uint64_t peer_identity_checksums[NUM_MAX_NODES] = {};
            uint64_t incoming_identity_checksums[NUM_MAX_NODES] = {};
            // Count plus an additive checksum is not a proof that the two
            // rank-local plans describe the same physical sequence.  The
            // validation path therefore copies the actual slot maps and
            // emits the compact original-token sequence for host validation
            // cross-rank checker.  This is terminal diagnostics only.
            std::vector<int> host_slot_original_tokens(
                NUM_MAX_NODES * num_max_dispatch_tokens_per_rank);
            std::vector<int> host_incoming_node_slots(
                NUM_MAX_NODES * num_max_dispatch_tokens_per_rank);
            CUDA_CHECK(hipMemcpy(&front_canary, plan.front_canary,
                                 sizeof(front_canary), hipMemcpyDeviceToHost));
            CUDA_CHECK(hipMemcpy(&back_canary, plan.back_canary,
                                 sizeof(back_canary), hipMemcpyDeviceToHost));
            CUDA_CHECK(hipMemcpy(&invariant_errors, plan.invariant_errors,
                                 sizeof(invariant_errors), hipMemcpyDeviceToHost));
            CUDA_CHECK(hipMemcpy(&record_stride, plan.record_stride,
                                 sizeof(record_stride), hipMemcpyDeviceToHost));
            CUDA_CHECK(hipMemcpy(&total_records, plan.total_records,
                                 sizeof(total_records), hipMemcpyDeviceToHost));
            CUDA_CHECK(hipMemcpy(&incoming_total_records,
                                 plan.incoming_total_records,
                                 sizeof(incoming_total_records),
                                 hipMemcpyDeviceToHost));
            CUDA_CHECK(hipMemcpy(&checksum, plan.checksum, sizeof(checksum),
                                 hipMemcpyDeviceToHost));
            CUDA_CHECK(hipMemcpy(&incoming_checksum, plan.incoming_checksum,
                                 sizeof(incoming_checksum),
                                 hipMemcpyDeviceToHost));
            CUDA_CHECK(hipMemcpy(peer_record_counts, plan.peer_record_counts,
                                 sizeof(peer_record_counts), hipMemcpyDeviceToHost));
            CUDA_CHECK(hipMemcpy(incoming_record_counts,
                                 plan.incoming_record_counts,
                                 sizeof(incoming_record_counts),
                                 hipMemcpyDeviceToHost));
            CUDA_CHECK(hipMemcpy(peer_identity_checksums,
                                 plan.peer_identity_checksums,
                                 sizeof(peer_identity_checksums),
                                 hipMemcpyDeviceToHost));
            CUDA_CHECK(hipMemcpy(incoming_identity_checksums,
                                 plan.incoming_identity_checksums,
                                 sizeof(incoming_identity_checksums),
                                 hipMemcpyDeviceToHost));
            CUDA_CHECK(hipMemcpy(host_slot_original_tokens.data(),
                                 plan.slot_original_tokens,
                                 host_slot_original_tokens.size() * sizeof(int),
                                 hipMemcpyDeviceToHost));
            CUDA_CHECK(hipMemcpy(host_incoming_node_slots.data(),
                                 plan.incoming_node_slots,
                                 host_incoming_node_slots.size() * sizeof(int),
                                 hipMemcpyDeviceToHost));
            EP_HOST_ASSERT(front_canary ==
                           layered_develop_detail::kCombineCompactFrontCanary);
            EP_HOST_ASSERT(back_canary ==
                           layered_develop_detail::kCombineCompactBackCanary);
            EP_HOST_ASSERT(invariant_errors == 0);
            EP_HOST_ASSERT(record_stride ==
                           static_cast<size_t>(hidden) * sizeof(hip_bfloat16));
            std::printf(
                "DEEPEP_COMBINE_COMPACT_PLAN rank=%d call=%d nodes=%d "
                "tokens=%d total_records=%u incoming_total_records=%u "
                "record_stride=%u checksum=%llu incoming_checksum=%llu "
                "peer_counts=[%d,%d,%d,%d] "
                "incoming_counts=[%d,%d,%d,%d] "
                "peer_identity=[%llu,%llu,%llu,%llu] "
                "incoming_identity=[%llu,%llu,%llu,%llu] "
                "invariant_errors=%u canary=PASS\n",
                rank, validate_call, combine_nodes, num_combined_tokens,
                total_records, incoming_total_records, record_stride,
                static_cast<unsigned long long>(checksum),
                static_cast<unsigned long long>(incoming_checksum),
                peer_record_counts[0], peer_record_counts[1],
                peer_record_counts[2], peer_record_counts[3],
                incoming_record_counts[0], incoming_record_counts[1],
                incoming_record_counts[2], incoming_record_counts[3],
                static_cast<unsigned long long>(peer_identity_checksums[0]),
                static_cast<unsigned long long>(peer_identity_checksums[1]),
                static_cast<unsigned long long>(peer_identity_checksums[2]),
                static_cast<unsigned long long>(peer_identity_checksums[3]),
                static_cast<unsigned long long>(incoming_identity_checksums[0]),
                static_cast<unsigned long long>(incoming_identity_checksums[1]),
                static_cast<unsigned long long>(incoming_identity_checksums[2]),
                static_cast<unsigned long long>(incoming_identity_checksums[3]),
                invariant_errors);
            for (int node = 0; node < combine_nodes; ++node) {
                if (node == rank / NUM_MAX_NVL_PEERS)
                    continue;
                // Emit every sequence in a single host write.  mpirun can
                // otherwise interleave one rank's comma-separated tokens
                // with another rank's plan marker, making the exact compact
                // cross-rank checker weaker than the device proof.
                std::string egress =
                    "DEEPEP_COMBINE_COMPACT_SEQUENCE rank=" +
                    std::to_string(rank) + " call=" +
                    std::to_string(validate_call) +
                    " direction=egress node=" + std::to_string(node) +
                    " slots=[";
                for (int slot = 0; slot < peer_record_counts[node]; ++slot) {
                    if (slot != 0)
                        egress += ",";
                    egress += std::to_string(host_slot_original_tokens[
                        node * num_max_dispatch_tokens_per_rank + slot]);
                }
                egress += "]\n";
                std::fputs(egress.c_str(), stdout);

                std::string ingress =
                    "DEEPEP_COMBINE_COMPACT_SEQUENCE rank=" +
                    std::to_string(rank) + " call=" +
                    std::to_string(validate_call) +
                    " direction=ingress node=" + std::to_string(node) +
                    " slots=[";
                for (int slot = 0; slot < incoming_record_counts[node]; ++slot) {
                    int original = -1;
                    for (int token = 0; token < num_combined_tokens; ++token) {
                        if (host_incoming_node_slots[
                                node * num_max_dispatch_tokens_per_rank + token] == slot) {
                            original = token;
                            break;
                        }
                    }
                    EP_HOST_ASSERT(original >= 0);
                    if (slot != 0)
                        ingress += ",";
                    ingress += std::to_string(original);
                }
                ingress += "]\n";
                std::fputs(ingress.c_str(), stdout);
            }
            std::fflush(stdout);
        }
    }


}


} // namespace internode_ll

} // namespace deep_ep
