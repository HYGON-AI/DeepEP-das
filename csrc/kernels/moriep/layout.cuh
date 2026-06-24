// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include "../configs.cuh"

namespace deep_ep {

using index_t = int64_t;

// MoriEP layered low-latency RDMA layout.
//
// MoriEP separates the shared RDMA region into two logical parts:
// - HDP region: local source/staging buffers.
// - XDP region: buffers written by remote ranks.
//
// The adapter keeps this layout private to csrc/kernels/moriep so the public
// DeepEP low-latency layout can evolve independently.
struct LowLatencyLayoutMori {
    size_t total_bytes = 0;
    size_t total_hdp_bytes = 0;
    size_t total_xdp_bytes = 0;

    void* shmemDispatchInpTokMemObj = nullptr;
    void* shmemDispatchOutTokMemObj = nullptr;
    void* shmemStagingTokMemObj = nullptr;
    void* shmemDispatchOutWeightsMemObj = nullptr;
    void* shmemOutIndicesMemObj = nullptr;
    void* interNodeChunkFlagMemObj = nullptr;
    void* nodeRecvTokenNumMemObj = nullptr;
    void* dispTokIdToSrcTokIdMemObj = nullptr;
    void* dispTokOffsetMemObj = nullptr;
    void* recvTokenNumMemObj = nullptr;
    void* shmemOutScalesMemObj = nullptr;

    void* shmemCombineInpTokMemObj = nullptr;
    void* crossDeviceBarrierMemObj = nullptr;
    void* shmemCombineReduceLocalNodeMemObj = nullptr;
    void* shmemCombineRecvMemObj = nullptr;
    void* shmemCombineOutTokMemObj = nullptr;

    template <typename out_ptr_t = void*, typename in_ptr_t = void*>
    out_ptr_t advance(const in_ptr_t& ptr, size_t count) {
        return reinterpret_cast<out_ptr_t>(reinterpret_cast<uint8_t*>(ptr) + count);
    }

    LowLatencyLayoutMori(void* rdma_hdp_buffer, void* rdma_xdp_buffer,
                         int num_max_dispatch_tokens_per_rank, int hidden,
                         int num_ranks, int num_experts, int top_k,
                         int scale_dim, int scale_type_size) {
        (void)num_experts;
        const int num_nodes = num_ranks / NUM_MAX_NVL_PEERS;
        const int num_scales = 0;
        const size_t num_total_tokens =
            static_cast<size_t>(num_max_dispatch_tokens_per_rank) * num_ranks;

        // MoriEP staging keeps token data, topk ids, weights and source token id.
        const size_t max_token_size =
            num_total_tokens * hidden * sizeof(hip_bfloat16);
        const size_t max_staging_token_size =
            num_total_tokens *
            (hidden * sizeof(hip_bfloat16) + top_k * sizeof(int64_t) +
             top_k * sizeof(float) + num_scales * sizeof(float) + sizeof(int64_t));
        const size_t max_weight_size = num_total_tokens * top_k * sizeof(float);
        const size_t max_indices_size = num_total_tokens * top_k * sizeof(int64_t);

        const size_t step_staging = ALIGN<size_t>(max_staging_token_size, 128);
        const size_t step_token = ALIGN<size_t>(max_token_size, 128);
        const size_t step_weight = ALIGN<size_t>(max_weight_size, 128);
        const size_t step_indices = ALIGN<size_t>(max_indices_size, 128);

        void* cur_hdp = rdma_hdp_buffer;
        void* cur_xdp = rdma_xdp_buffer;

        shmemStagingTokMemObj = cur_hdp;
        cur_hdp = advance(cur_hdp, step_staging);

        shmemDispatchInpTokMemObj = cur_xdp;
        cur_xdp = advance(cur_xdp, step_staging);

        const size_t inter_node_chunk_flag_size =
            static_cast<size_t>(num_nodes) * num_max_dispatch_tokens_per_rank * sizeof(uint64_t);
        interNodeChunkFlagMemObj = cur_xdp;
        cur_xdp = advance(cur_xdp, ALIGN<size_t>(inter_node_chunk_flag_size, 128));

        const size_t node_token_num_signal_size =
            static_cast<size_t>(num_nodes) * sizeof(uint64_t);
        nodeRecvTokenNumMemObj = cur_xdp;
        cur_xdp = advance(cur_xdp, ALIGN<size_t>(node_token_num_signal_size, 128));

        shmemDispatchOutTokMemObj = cur_xdp;
        cur_xdp = advance(cur_xdp, step_token);

        shmemOutIndicesMemObj = cur_xdp;
        cur_xdp = advance(cur_xdp, step_indices);

        shmemDispatchOutWeightsMemObj = cur_xdp;
        cur_xdp = advance(cur_xdp, step_weight);

        const size_t max_num_out_token =
            static_cast<size_t>(num_ranks) * num_max_dispatch_tokens_per_rank * top_k *
            sizeof(index_t);
        dispTokIdToSrcTokIdMemObj = cur_xdp;
        cur_xdp = advance(cur_xdp, ALIGN<size_t>(max_num_out_token, 128));

        dispTokOffsetMemObj = cur_xdp;
        cur_xdp = advance(cur_xdp, ALIGN<size_t>(sizeof(index_t), 128));

        const size_t token_num_signal_size =
            static_cast<size_t>(num_ranks) * sizeof(index_t) * 2 * 4;
        recvTokenNumMemObj = cur_xdp;
        cur_xdp = advance(cur_xdp, ALIGN<size_t>(token_num_signal_size, 128));

        const size_t max_scale_size =
            static_cast<size_t>(num_ranks) * num_max_dispatch_tokens_per_rank *
            scale_dim * scale_type_size;
        shmemOutScalesMemObj = cur_xdp;
        cur_xdp = advance(cur_xdp, ALIGN<size_t>(max_scale_size, 128));

        shmemCombineInpTokMemObj = cur_xdp;
        cur_xdp = advance(cur_xdp, step_staging);

        const size_t barrier_size = static_cast<size_t>(num_ranks) * 2 * sizeof(uint64_t);
        crossDeviceBarrierMemObj = cur_xdp;
        cur_xdp = advance(cur_xdp, ALIGN<size_t>(barrier_size, 128));

        shmemCombineReduceLocalNodeMemObj = cur_hdp;
        cur_hdp = advance(cur_hdp, step_staging);

        shmemCombineRecvMemObj = cur_xdp;
        cur_xdp = advance(cur_xdp, step_staging);

        shmemCombineOutTokMemObj = cur_xdp;
        cur_xdp = advance(cur_xdp, step_token);

        total_hdp_bytes =
            reinterpret_cast<uint8_t*>(cur_hdp) - reinterpret_cast<uint8_t*>(rdma_hdp_buffer);
        total_xdp_bytes =
            reinterpret_cast<uint8_t*>(cur_xdp) - reinterpret_cast<uint8_t*>(rdma_xdp_buffer);
        total_bytes = total_hdp_bytes + total_xdp_bytes;
    }
};

} // namespace deep_ep
