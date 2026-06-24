// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "../configs.cuh"
#include "../exception.cuh"
#include "layout.cuh"

#include "utils.cuh"
#include <iostream>

#include "hip/hip_runtime.h"

#include "../shmem_wrapper.cuh"

#ifndef MAX_EXPERTS_PER_TOKEN
#define MAX_EXPERTS_PER_TOKEN 9
#endif

namespace deep_ep::internode {

__device__ inline int64_t* get_p2p_ptr_int64_t(void* dest, int rank, int dst_rank) {
    return reinterpret_cast<int64_t*>(shmem_get_p2p_ptr(dest, rank, dst_rank));
}

__device__ inline uint64_t* get_p2p_ptr_uint64_t(void* dest, int rank, int dst_rank) {
    return reinterpret_cast<uint64_t*>(shmem_get_p2p_ptr(dest, rank, dst_rank));
}

__device__ inline uint8_t* get_p2p_ptr_uint8_t(void* dest, int rank, int dst_rank) {
    return reinterpret_cast<uint8_t*>(shmem_get_p2p_ptr(dest, rank, dst_rank));
}

__device__ inline uint16_t* get_p2p_ptr_uint16_t(void* dest, int rank, int dst_rank) {
    return reinterpret_cast<uint16_t*>(shmem_get_p2p_ptr(dest, rank, dst_rank));
}

__device__ inline __hip_bfloat16* get_p2p_ptr_bf16(void* dest, int rank, int dst_rank) {
    return reinterpret_cast<__hip_bfloat16*>(shmem_get_p2p_ptr(dest, rank, dst_rank));
}

__device__ inline float* get_p2p_ptr_float(void* dest, int rank, int dst_rank) {
    return reinterpret_cast<float*>(shmem_get_p2p_ptr(dest, rank, dst_rank));
}

} // namespace deep_ep::internode

namespace deep_ep {

namespace moriep {
// #define KERNEL_TIMEOUT_CYCLES 200000000000ull  // 200G cycles ~= 100s
#define KERNEL_TIMEOUT_CYCLES 3000000000000000ll

static __device__ __forceinline__ int64_t atomicAddInt64(int64_t* address, int64_t val) {
    return (int64_t)atomicAdd(
        reinterpret_cast<unsigned long long*>(address),
        static_cast<unsigned long long>(val)
    );
}

__device__ __forceinline__ void
internode_ll_putmem_nbi(void* dst_ptr, void* src_ptr,
                        int num_ranks, int dst_rank, int expert_idx,
                        int msg_bytes) {
  internode::shmemx_int8_put_nbi_warp_dp(
      reinterpret_cast<signed char*>(dst_ptr), reinterpret_cast<signed char*>(src_ptr),
      msg_bytes, (expert_idx + 1) * num_ranks + dst_rank, dst_rank);
}

__device__ __forceinline__ void
internode_ll_long_atomic_add(long* dest, const long &value,
                             int num_ranks, int dst_rank, int expert_idx) {
  internode::shmem_long_atomic_add_dp(dest, value,
      (expert_idx + 1) * num_ranks + dst_rank, dst_rank);
}

__global__ __launch_bounds__(1024, 1) void EpDispatchCopyToStaging(
                                        int rank,
                                        int num_ranks,
                                        int gpuPerNode,
                                        int numExpertPerToken,
                                        int numExpertPerRank,
                                        int num_tokens,

                                        int curRankNumToken,
                                        int hiddenDim,

                                        void* inpTokenBuf,
                                        uint8_t* scalesBuf,
                                        int scaleDim,
                                        int scaleTypeSize,
                                        int token_bytes,
                                        int64_t* tokenIndices,
                                        float* weightsBuf,
                                        void* shmemStagingTokMemObj
) {
    size_t maxNumInpTokenPerRank = num_tokens;
    size_t MaxNumTokensToRecv = num_ranks * num_tokens;

    int thdId = threadIdx.x;
    int thdNum = blockDim.x;
    int laneId = threadIdx.x & (warpSize - 1);
    int warpId = thdId / warpSize;
    int warpNum = blockDim.x / warpSize;
    int blockNum = gridDim.x;
    int blockId = blockIdx.x;
    int globalThdId = blockIdx.x * blockDim.x + threadIdx.x;
    int globalThdNum = gridDim.x * blockDim.x;
    int globalWarpId = blockIdx.x * warpNum + warpId;
    int globalWarpNum = gridDim.x * warpNum;
    int nullTokenId = num_ranks * MaxNumTokensToRecv;
    int myPe = rank;
    int npes = num_ranks;
    int myNode = myPe / gpuPerNode;
    int nNodes = npes / gpuPerNode;
    assert(numExpertPerToken < warpSize);
    size_t hiddenBytes = hiddenDim * token_bytes;
    size_t indexBytes = numExpertPerToken * sizeof(index_t);
    size_t weightBytes = numExpertPerToken * sizeof(float);
    size_t srcTokenIdBytes = sizeof(index_t);
    size_t scaleBytes = (scaleDim == 0) ? 0 : scaleDim * scaleTypeSize;
    size_t xferBytes = hiddenBytes + indexBytes + weightBytes + scaleBytes + srcTokenIdBytes;    //


    if (curRankNumToken == 0) return;

    index_t warpsPerToken = (globalWarpNum + curRankNumToken - 1) / curRankNumToken;
    index_t hiddenDimPerWarp = (hiddenDim + warpsPerToken - 1) / warpsPerToken;

  // First copy to staging buffer
  for (int i = globalWarpId; i < (curRankNumToken * warpsPerToken); i += globalWarpNum) {
    index_t tokenId = i / warpsPerToken;
    index_t inTokenPartId = i % warpsPerToken;
    index_t hiddenDimOffset = inTokenPartId * hiddenDimPerWarp;
    index_t hiddenDimSize =
        max(0, min(hiddenDim - hiddenDimOffset, hiddenDimPerWarp));

    uint8_t* stagingPtr = reinterpret_cast<uint8_t*>(shmemStagingTokMemObj);
    size_t stagingTokOffset = tokenId * xferBytes;
    WarpCopy<uint8_t, 4>(stagingPtr + stagingTokOffset + hiddenDimOffset * token_bytes,
                               reinterpret_cast<uint8_t*>(inpTokenBuf) +
                                   tokenId * hiddenBytes + hiddenDimOffset * token_bytes,
                               hiddenDimSize * token_bytes);
    if (inTokenPartId != 0) continue;
    WarpCopy<uint8_t, 4>(stagingPtr + stagingTokOffset + hiddenBytes,
                               reinterpret_cast<uint8_t*>(tokenIndices) + tokenId * indexBytes,
                               indexBytes);
    WarpCopy<uint8_t, 4>(stagingPtr + stagingTokOffset + hiddenBytes + indexBytes,
                               reinterpret_cast<uint8_t*>(weightsBuf) + tokenId * weightBytes,
                               weightBytes);
    if (scalesBuf && (scaleBytes > 0))
      WarpCopy<uint8_t, 4>(
          stagingPtr + stagingTokOffset + hiddenBytes + indexBytes + weightBytes,
          reinterpret_cast<uint8_t*>(scalesBuf) + tokenId * scaleBytes, scaleBytes);

    if (laneId == 0)
      reinterpret_cast<index_t*>(stagingPtr + stagingTokOffset + hiddenBytes + indexBytes +
                                 weightBytes + scaleBytes)[0] =
          tokenId + rank * maxNumInpTokenPerRank;
  }
}

inline __device__ void DispatchInterNodeLLSendDCU(
                                          int rank,
                                          int num_ranks,
                                          int gpuPerNode,
                                          int numExpertPerToken,
                                          int numExpertPerRank,
                                          int num_tokens,

                                          int curRankNumToken,
                                          int hiddenDim,
                                          int rdmaBlockNum,

                                          int64_t* tokenIndices, // topk
                                          int64_t*  dispDestTokIdMap,
                                          int64_t* interNodeDispSendMap,
                                          int64_t* blockFlagCounter,

                                          int numQpPerPe,

                                          uint8_t* scalesBuf,
                                          int scaleDim,
                                          int scaleTypeSize,
                                          int token_bytes,

                                          void* shmemStagingTokMemObj,
                                          void* shmemDispatchInpTokMemObj,
                                          void* interNodeChunkFlagMemObj,
                                          int64_t* interNodeBlocksBarrier,
                                          void* nodeRecvTokenNumMemObj
                                        ) {
  // int token_bytes = 2;
  int maxNumInpTokenPerRank = num_tokens;
  int MaxNumTokensToRecvPerRank = maxNumInpTokenPerRank;
  int MaxNumTokensToRecv = num_ranks * num_tokens;

  int thdId = threadIdx.x;
  int thdNum = blockDim.x;
  int laneId = threadIdx.x & (warpSize - 1);
  int warpId = thdId / warpSize;
  int warpNum = blockDim.x / warpSize;
  int blockNum = gridDim.x;
  int blockId = blockIdx.x;
  int globalThdId = blockIdx.x * blockDim.x + threadIdx.x;
  int globalThdNum = gridDim.x * blockDim.x;
  int globalWarpId = blockIdx.x * warpNum + warpId;
  int globalWarpNum = gridDim.x * warpNum;
  int nullTokenId = num_ranks * MaxNumTokensToRecv;
  int myPe = rank;
  int npes = num_ranks;
  int myNode = myPe / gpuPerNode;
  int nNodes = npes / gpuPerNode;
  assert(numExpertPerToken < warpSize);
  size_t hiddenBytes = hiddenDim * token_bytes;
  size_t indexBytes = numExpertPerToken * sizeof(index_t);
  size_t weightBytes = numExpertPerToken * sizeof(float);
  size_t srcTokenIdBytes = sizeof(index_t);
  size_t scaleBytes = (scaleDim == 0) ? 0 : scaleDim * scaleTypeSize;
  size_t xferBytes = hiddenBytes + indexBytes + weightBytes + scaleBytes + srcTokenIdBytes;    //

  int maxChunkNum = CeilDiv(maxNumInpTokenPerRank, warpSize);
  int num_chunk = CeilDiv(curRankNumToken, warpSize);

  for(int node_idx = blockId;node_idx < nNodes;node_idx+=rdmaBlockNum){
    if(node_idx == myNode){
      continue;
    }

    int proxyPe = node_idx * gpuPerNode + (rank % gpuPerNode);
    for(int chunk_idx = warpId;chunk_idx < num_chunk; chunk_idx+=warpNum){
      int chunkStartTokenIdx = chunk_idx * warpSize;
      int chunkEndTokenIdx = min(chunkStartTokenIdx + warpSize, curRankNumToken);
      int tokenNum = chunkEndTokenIdx - chunkStartTokenIdx;

      if(tokenNum <= 0) continue;

      uint8_t* src_base_ptr = reinterpret_cast<uint8_t*>(shmemStagingTokMemObj);
      int64_t src_offset = chunkStartTokenIdx * xferBytes;
      uint8_t* src_ptr = src_base_ptr + src_offset;

      index_t flagSlotId = 0;
      if (laneId == 0) {
        flagSlotId = (index_t)atomicAddInt64(blockFlagCounter + node_idx, 1);
      }
      flagSlotId = __shfl(flagSlotId, 0);
      int64_t destTokIdOffset = flagSlotId * warpSize;
      uint8_t* dest_base_ptr = reinterpret_cast<uint8_t*>(shmemDispatchInpTokMemObj);
      int64_t dest_offset = ((int64_t)myNode * MaxNumTokensToRecvPerRank + destTokIdOffset) * xferBytes;
      uint8_t* dest_ptr = dest_base_ptr + dest_offset;

      internode_ll_putmem_nbi((void*)dest_ptr,
                              (void*)src_ptr,
                              num_ranks,
                              proxyPe,
                              chunk_idx % numQpPerPe,
                              tokenNum * xferBytes
                            );

      int64_t* dest_signal_ptr = reinterpret_cast<int64_t*>(interNodeChunkFlagMemObj) +
                            (myNode * maxChunkNum + flagSlotId);
      if(laneId==0){
        internode_ll_long_atomic_add(
                              dest_signal_ptr,
                              tokenNum + 1,
                              num_ranks,
                              proxyPe,
                              chunk_idx % numQpPerPe
                            );
      }

      int baseTokenIdxInChunk = chunkStartTokenIdx;

      int total_slots = tokenNum * numExpertPerToken;
      for (int cur_idx = laneId; cur_idx < total_slots; cur_idx += warpSize) {
          int dest_expert_idx = tokenIndices[baseTokenIdxInChunk * numExpertPerToken + cur_idx];
          int dest_expert_node = dest_expert_idx / numExpertPerRank / gpuPerNode;

          int relativeTokenId = cur_idx / numExpertPerToken;
          int tokenId = baseTokenIdxInChunk + relativeTokenId;

          int localSlotOffset = relativeTokenId;
          int destTokId = flagSlotId * warpSize + localSlotOffset;

          if (dest_expert_node == node_idx) {
              interNodeDispSendMap[tokenId * nNodes + dest_expert_node] = destTokId;
          }
      }

    }
  }

  if(blockId == myNode){
    int total_experts_select = curRankNumToken * numExpertPerToken;
    for(int cur_idx = thdId;cur_idx < total_experts_select;cur_idx+=thdNum){
      int cur_expert_idx = tokenIndices[cur_idx];
      int cur_expert_node = cur_expert_idx / numExpertPerRank / gpuPerNode;
      if(cur_expert_node != myNode){
        dispDestTokIdMap[cur_idx] = nullTokenId;
      }
    }
  }



}

inline __device__ void DispatchInterNodeLLRecv(
                                              int rank,
                                              int num_ranks,
                                              int gpuPerNode,
                                              int numExpertPerToken,
                                              int numExpertPerRank,
                                              int num_tokens,
                                              int hiddenDim,

                                              int rdmaBlockNum,

                                              int64_t* destPeTokenCounter,

                                              int64_t* interNodeDispDestTokIdMap,

                                              uint8_t* scalesBuf,
                                              int scaleDim,
                                              int scaleTypeSize,
                                              int token_bytes,
                                              void* shmemOutScalesMemObj,

                                              void* interNodeChunkFlagMemObj,
                                              void* nodeRecvTokenNumMemObj,
                                              void* shmemDispatchInpTokMemObj,
                                              void* shmemDispatchOutTokMemObj,
                                              void* shmemOutIndicesMemObj,
                                              void* shmemDispatchOutWeightsMemObj,
                                              void* dispTokIdToSrcTokIdMemObj,
                                              void* dispTokOffsetMemObj
                                        ) {
  // size_t token_bytes = 2;
  size_t maxNumInpTokenPerRank = num_tokens;
  size_t MaxNumTokensToRecvPerRank = maxNumInpTokenPerRank;
  size_t MaxNumTokensToRecv = num_ranks * num_tokens;

  int thdId = threadIdx.x;
  int thdNum = blockDim.x;
  int laneId = threadIdx.x & (warpSize - 1);
  int warpId = thdId / warpSize;
  int warpNum = blockDim.x / warpSize;
  int blockNum = gridDim.x;
  int blockId = blockIdx.x;
  int globalThdId = blockIdx.x * blockDim.x + threadIdx.x;
  int globalThdNum = gridDim.x * blockDim.x;
  int globalWarpId = blockIdx.x * warpNum + warpId;
  int globalWarpNum = gridDim.x * warpNum;
  int nullTokenId = num_ranks * MaxNumTokensToRecv;
  int myPe = rank;
  int npes = num_ranks;
  int myNode = myPe / gpuPerNode;
  int nNodes = npes / gpuPerNode;
  assert(numExpertPerToken < warpSize);
  size_t hiddenBytes = hiddenDim * token_bytes;
  size_t indexBytes = numExpertPerToken * sizeof(index_t);
  size_t weightBytes = numExpertPerToken * sizeof(float);
  size_t srcTokenIdBytes = sizeof(index_t);
  size_t scaleBytes = (scaleDim == 0) ? 0 : scaleDim * scaleTypeSize;
  size_t xferBytes = hiddenBytes + indexBytes + weightBytes + scaleBytes + srcTokenIdBytes;    //


  int maxChunkNum = CeilDiv((int)maxNumInpTokenPerRank, (int)warpSize);

  uint64_t* chunkFlag = reinterpret_cast<uint64_t*>(interNodeChunkFlagMemObj);
  uint64_t* nodeRecvTokenNum = reinterpret_cast<uint64_t*>(nodeRecvTokenNumMemObj);
  uint8_t* stagingPtr = reinterpret_cast<uint8_t*>(shmemDispatchInpTokMemObj);

  int localPeTokenCounter = 0;
  // expert -> token -> node
  for (int i = globalWarpId;
       i < maxNumInpTokenPerRank * numExpertPerToken * (nNodes - 1);
       i += rdmaBlockNum * warpNum) {

    int expertId = i % numExpertPerToken;
    int tokenId = i / numExpertPerToken % maxNumInpTokenPerRank;
    int nodeId = i / numExpertPerToken / maxNumInpTokenPerRank;

    int node = (myNode + 1 + nodeId) % nNodes;
    int k = tokenId / warpSize;
    int startTokenIdx = k * warpSize;

    uint64_t thisChunkTokenNum = 0;
    index_t nodeFlag = 0;
    if (laneId == 0) {

      long long int start_time = wall_clock64();
      while (1) {
        thisChunkTokenNum = __hip_atomic_load(&chunkFlag[node * maxChunkNum + k], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        if (thisChunkTokenNum > 0) break;
        if ((clock64() - start_time) > KERNEL_TIMEOUT_CYCLES) {
          printf("Mori Error: DispatchInterNodeLLRecv Kernel Timeout waiting for RDMA data from node %d\n", node);
          thisChunkTokenNum = 1;
          break;
        }
      }
    }

    thisChunkTokenNum = __shfl(thisChunkTokenNum, 0) - 1;
    int endTokenIdx = startTokenIdx + thisChunkTokenNum;
    if (tokenId >= endTokenIdx) continue;
    int globalTokenId = node * MaxNumTokensToRecvPerRank + tokenId;
    index_t* indices =
        reinterpret_cast<index_t*>(stagingPtr + globalTokenId * xferBytes + hiddenBytes);
    int lanePe = -1;
    if (laneId < numExpertPerToken) {
      lanePe = indices[laneId] / numExpertPerRank;
      assert((lanePe < num_ranks) && (lanePe >= 0));
    }
    index_t srcTokId =
        reinterpret_cast<index_t*>(stagingPtr + globalTokenId * xferBytes + hiddenBytes +
                                   indexBytes + weightBytes + scaleBytes)[0];
    int destPe = __shfl(lanePe, expertId);
    int destNode = destPe / gpuPerNode;
    bool shouldSkip = (destNode != myNode) || __any((laneId < expertId) && (destPe == lanePe));
    if (shouldSkip) {
      if (laneId == 0)
        interNodeDispDestTokIdMap[globalTokenId * numExpertPerToken + expertId] = nullTokenId;
      continue;
    }

    int destTokId = 0;
    if (laneId == 0) {
      int64_t* dispTokOffsetPtr = internode::get_p2p_ptr_int64_t((void*)(dispTokOffsetMemObj), rank, destPe);
      destTokId = (int)atomicAddInt64(dispTokOffsetPtr, 1);
      interNodeDispDestTokIdMap[globalTokenId * numExpertPerToken + expertId] =
          destPe * MaxNumTokensToRecv + destTokId;

      int64_t* dispTokIdToSrcTokIdMemObjPtr = internode::get_p2p_ptr_int64_t((void*)(dispTokIdToSrcTokIdMemObj), rank, destPe);
      dispTokIdToSrcTokIdMemObjPtr[destTokId] = srcTokId;
    }
    if ((destPe % gpuPerNode) == laneId) localPeTokenCounter++;
    destTokId = __shfl(destTokId, 0);

    uint8_t* dispOutTokenPtr = internode::get_p2p_ptr_uint8_t((void*)(shmemDispatchOutTokMemObj), rank, destPe);
    uint8_t* dispOutTopkIdxPtr = internode::get_p2p_ptr_uint8_t((void*)(shmemOutIndicesMemObj), rank, destPe);
    uint8_t* dispOutTopkWeightPtr = internode::get_p2p_ptr_uint8_t((void*)(shmemDispatchOutWeightsMemObj), rank, destPe);
    uint8_t* dispOutScalePtr = internode::get_p2p_ptr_uint8_t((void*)(shmemOutScalesMemObj), rank, destPe);
    WarpCopy<uint8_t, 4>(
        dispOutTokenPtr + destTokId * hiddenBytes,
        stagingPtr + globalTokenId * xferBytes, hiddenBytes);
    WarpCopy<uint8_t, 4>(
        dispOutTopkIdxPtr + destTokId * indexBytes,
        stagingPtr + globalTokenId * xferBytes + hiddenBytes, indexBytes);
    WarpCopy<uint8_t, 4>(
        dispOutTopkWeightPtr + destTokId * weightBytes,
        stagingPtr + globalTokenId * xferBytes + hiddenBytes + indexBytes, weightBytes);
    if ((scaleBytes > 0)) {
      WarpCopy<uint8_t, 4>(
          dispOutScalePtr + destTokId * scaleBytes,
          stagingPtr + globalTokenId * xferBytes + hiddenBytes + indexBytes + weightBytes,
          scaleBytes);
    }
  }
  if (laneId < gpuPerNode) {
    int destPe = myNode * gpuPerNode + laneId;
    int counter = (int)atomicAddInt64(destPeTokenCounter + destPe, localPeTokenCounter);
  }
}


inline __device__ void DispatchIntraNode(
                                          int rank,
                                          int num_ranks,
                                          int gpuPerNode,
                                          int numExpertPerToken,
                                          int numExpertPerRank,
                                          int num_tokens,

                                          int curRankNumToken,
                                          int hiddenDim,
                                          int rdmaBlockNum,

                                          void* inpTokenBuf,
                                          int64_t* tokenIndices,  // topk_idx
                                          float* weightsBuf,

                                          int64_t* dispDestTokIdMap,
                                          int64_t* destPeTokenCounter,

                                          uint8_t* scalesBuf,
                                          int scaleDim,
                                          int scaleTypeSize,
                                          int token_bytes,
                                          void* shmemOutScalesMemObj,
                                          // shmem
                                          void* dispTokOffsetMemObj,
                                          void* shmemDispatchOutTokMemObj,
                                          void* shmemOutIndicesMemObj,
                                          void* shmemDispatchOutWeightsMemObj,
                                          void* dispTokIdToSrcTokIdMemObj
                                        ) {
  // size_t token_bytes = 2;
  size_t maxNumInpTokenPerRank = num_tokens;
  size_t MaxNumTokensToRecvPerRank = maxNumInpTokenPerRank;
  size_t MaxNumTokensToRecv = num_ranks * num_tokens;

  int thdId = threadIdx.x;
  int thdNum = blockDim.x;
  int laneId = threadIdx.x & (warpSize - 1);
  int warpId = thdId / warpSize;
  int warpNum = blockDim.x / warpSize;
  int blockNum = gridDim.x;
  int blockId = blockIdx.x;
  int globalThdId = blockIdx.x * blockDim.x + threadIdx.x;
  int globalThdNum = gridDim.x * blockDim.x;
  int globalWarpId = blockIdx.x * warpNum + warpId;
  int globalWarpNum = gridDim.x * warpNum;
  int nullTokenId = num_ranks * MaxNumTokensToRecv;
  int myPe = rank;
  int npes = num_ranks;
  int myNode = myPe / gpuPerNode;
  int nNodes = npes / gpuPerNode;
  assert(numExpertPerToken < warpSize);
  size_t hiddenBytes = hiddenDim * token_bytes;
  size_t indexBytes = numExpertPerToken * sizeof(index_t);
  size_t weightBytes = numExpertPerToken * sizeof(float);
  size_t srcTokenIdBytes = sizeof(index_t);
  size_t scaleBytes = (scaleDim == 0) ? 0 : scaleDim * scaleTypeSize;
  size_t xferBytes = hiddenBytes + indexBytes + weightBytes + scaleBytes + srcTokenIdBytes;    //

  int blockOffset = rdmaBlockNum;
  int hslBlockNum = blockNum - rdmaBlockNum;
  int tokenPerBlock = (curRankNumToken + hslBlockNum - 1) / hslBlockNum;
  int startTokenIdx = (blockId - blockOffset) * tokenPerBlock;
  int endTokenIdx = std::min(startTokenIdx + tokenPerBlock, curRankNumToken);

  int localPeTokenCounter = 0;

  for (int i = warpId; i < (endTokenIdx - startTokenIdx) * numExpertPerToken; i += warpNum) {
    index_t tokenId = i / numExpertPerToken + startTokenIdx;
    index_t destPe = tokenIndices[startTokenIdx * numExpertPerToken + i] / numExpertPerRank;
    int destNode = destPe / gpuPerNode;

    int lanePe = -1, laneNode = -1;
    if (laneId < numExpertPerToken) {
      lanePe = (tokenIndices[tokenId * numExpertPerToken + laneId] / numExpertPerRank);
      laneNode = lanePe / gpuPerNode;
    };

    // Deduplicate
    index_t inTokenExpertId = i % numExpertPerToken;
    if (destNode == myNode) {
      if (__any((laneId < inTokenExpertId) && (destPe == lanePe))) {
        if (laneId == 0)
          dispDestTokIdMap[startTokenIdx * numExpertPerToken + i] = nullTokenId;
        continue;
      }

      index_t tokenExpertId = tokenId * numExpertPerToken + inTokenExpertId;
      index_t destTokId = 0;
      if (laneId == 0) {
        int64_t* dispTokOffsetPtr = internode::get_p2p_ptr_int64_t((void*)(dispTokOffsetMemObj), rank, destPe);
        destTokId = (index_t)atomicAddInt64(dispTokOffsetPtr, 1);

        dispDestTokIdMap[tokenExpertId] = destPe * MaxNumTokensToRecv + destTokId;

        int64_t* dispTokIdToSrcTokIdMemObjPtr = internode::get_p2p_ptr_int64_t((void*)(dispTokIdToSrcTokIdMemObj), rank, destPe);
        dispTokIdToSrcTokIdMemObjPtr[destTokId] = rank * maxNumInpTokenPerRank + tokenId;

      }
      if (laneId == (destPe % gpuPerNode)) localPeTokenCounter++;
      destTokId = __shfl(destTokId, 0);
      size_t srcTokOffset = tokenId * hiddenDim;
      size_t destTokOffset = destTokId * hiddenDim;

      if(token_bytes==2){
        uint16_t* remoteTokenPtr = internode::get_p2p_ptr_uint16_t((void*)(shmemDispatchOutTokMemObj), rank, destPe);
        const uint16_t* localTokenPtr = reinterpret_cast<uint16_t*>(inpTokenBuf);
        WarpCopy(remoteTokenPtr + destTokOffset, localTokenPtr + srcTokOffset, hiddenDim);
      }else{
        uint8_t* remoteTokenPtr = internode::get_p2p_ptr_uint8_t((void*)(shmemDispatchOutTokMemObj), rank, destPe);
        const uint8_t* localTokenPtr = reinterpret_cast<uint8_t*>(inpTokenBuf);
        WarpCopy<uint8_t, 2>(remoteTokenPtr + destTokOffset, localTokenPtr + srcTokOffset, hiddenDim);
      }

      index_t* remoteIndexPtr = internode::get_p2p_ptr_int64_t((void*)(shmemOutIndicesMemObj), rank, destPe);
      const index_t* localIndexPtr = tokenIndices;
      WarpCopy(remoteIndexPtr + destTokId * numExpertPerToken,
              localIndexPtr + tokenId * numExpertPerToken,
              numExpertPerToken);


      float* remoteWeightPtr = internode::get_p2p_ptr_float((void*)(shmemDispatchOutWeightsMemObj), rank, destPe);
      const float* localWeightPtr = weightsBuf;
      WarpCopy(remoteWeightPtr + destTokId * numExpertPerToken,
                    localWeightPtr + tokenId * numExpertPerToken,
                    numExpertPerToken);

      uint8_t* remoteScalePtr = internode::get_p2p_ptr_uint8_t((void*)(shmemOutScalesMemObj), rank, destPe);
      if (scalesBuf && (scaleBytes > 0)) {
        WarpCopy(
            remoteScalePtr + destTokId * scaleBytes,
            scalesBuf + tokenId * scaleBytes, scaleBytes);
      }
    }
  }

  if (laneId < gpuPerNode) {
    int destPe = myNode * gpuPerNode + laneId;
    int counter = (int)atomicAddInt64(destPeTokenCounter + destPe, localPeTokenCounter);
  }
}


//
inline __device__ void DispatchSync(
                                    int rank,
                                    int num_ranks,
                                    int gpuPerNode,
                                    int numExpertPerToken,
                                    int numExpertPerRank,
                                    int num_tokens,

                                    int curRankNumToken,
                                    int hiddenDim,

                                    int64_t* dispatchGridBarrier,
                                    int64_t* destPeTokenCounter,
                                    int64_t* totalRecvTokenNum,
                                    int64_t* crossDeviceBarrierFlag,
                                    int64_t* combineGridBarrier,

                                    void* recvTokenNumMemObj,
                                    void* dispTokOffsetMemObj
                                    ) {
  size_t token_bytes = 2;
  size_t maxNumInpTokenPerRank = num_tokens;
  size_t MaxNumTokensToRecvPerRank = maxNumInpTokenPerRank;
  size_t MaxNumTokensToRecv = num_ranks * num_tokens;

  int thdId = threadIdx.x;
  int thdNum = blockDim.x;
  int laneId = threadIdx.x & (warpSize - 1);
  int warpId = thdId / warpSize;
  int warpNum = blockDim.x / warpSize;
  int blockNum = gridDim.x;
  int blockId = blockIdx.x;
  int globalThdId = blockIdx.x * blockDim.x + threadIdx.x;
  int globalThdNum = gridDim.x * blockDim.x;
  int globalWarpId = blockIdx.x * warpNum + warpId;
  int globalWarpNum = gridDim.x * warpNum;
  int nullTokenId = num_ranks * MaxNumTokensToRecv;
  int myPe = rank;
  int npes = num_ranks;
  int myNode = myPe / gpuPerNode;
  int nNodes = npes / gpuPerNode;
  assert(numExpertPerToken < warpSize);
  size_t hiddenBytes = hiddenDim * token_bytes;
  size_t indexBytes = numExpertPerToken * sizeof(index_t);
  size_t weightBytes = numExpertPerToken * sizeof(float);
  size_t srcTokenIdBytes = sizeof(index_t);
  size_t xferBytes = hiddenBytes + indexBytes + weightBytes + srcTokenIdBytes;

  int nodePeOffset = myNode * gpuPerNode;

  int finishedWarp = 0;
  if (laneId == 0) finishedWarp = (int)atomicAddInt64(dispatchGridBarrier, 1);
  finishedWarp = __shfl(finishedWarp, 0);
  if ((finishedWarp + 1) == globalWarpNum) {
    if (laneId < gpuPerNode) {
      int destPe = myNode * gpuPerNode + laneId;
      int num_node_tokens =  __hip_atomic_load(destPeTokenCounter + destPe, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_SYSTEM);
      index_t numTokenSignal = num_node_tokens + 1;

      index_t* signal = internode::get_p2p_ptr_int64_t((void*)recvTokenNumMemObj, rank, destPe) + myPe;
      __hip_atomic_store(signal, numTokenSignal, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    if (laneId == 0) dispatchGridBarrier[0] = 0;

    index_t* recvTokenNums = reinterpret_cast<index_t*>(recvTokenNumMemObj);
    for (int destPe = nodePeOffset + laneId; destPe < (nodePeOffset + gpuPerNode);
         destPe += warpSize) {
      index_t* signal = recvTokenNums + destPe;
      index_t recvTokenNum;
      long long int start_time = clock64();
      do {
        recvTokenNum = __hip_atomic_load(signal, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);

        if ((clock64() - start_time) > KERNEL_TIMEOUT_CYCLES) {
          printf("Mori Error: DispatchSync Timeout waiting for SYnc\n");

          recvTokenNum = 1;
          break;
        }
      } while (recvTokenNum <= 0);
      recvTokenNum = recvTokenNum - 1;

      atomicAddInt64(totalRecvTokenNum, recvTokenNum);
      __threadfence_system();
      __hip_atomic_store(signal, 0, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_SYSTEM);
      __hip_atomic_store(destPeTokenCounter + destPe, 0, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_SYSTEM);
    }

    if (laneId == 0) {
      index_t* dispTokOffsetMemObjPtr = reinterpret_cast<index_t*>(dispTokOffsetMemObj);
      dispTokOffsetMemObjPtr[0] = 0;
      atomicAddInt64(crossDeviceBarrierFlag, 1);
      combineGridBarrier[1] = 0;
    }
  }
}


__global__ __launch_bounds__(1024, 1) void EpDispatchInterNodeV1KernelLowLatency(
                                                    int rank,
                                                    int num_ranks,
                                                    int gpuPerNode,
                                                    int numExpertPerToken,
                                                    int numExpertPerRank,
                                                    int num_tokens,
                                                    int curRankNumToken,
                                                    int hiddenDim,
                                                    int rdmaBlockNum,
                                                    int numQpPerPe,

                                                    void* inpTokenBuf,
                                                    int64_t* tokenIndices,
                                                    float* weightsBuf,

                                                    int64_t* dispDestTokIdMap,
                                                    int64_t* interNodeDispDestTokIdMap,
                                                    int64_t* interNodeDispSendMap,

                                                    uint8_t* scalesBuf,
                                                    int scaleDim,
                                                    int scaleTypeSize,
                                                    int token_bytes,
                                                    void* shmemOutScalesMemObj,

                                                    void* shmemStagingTokMemObj,
                                                    void* shmemDispatchInpTokMemObj,
                                                    void* interNodeChunkFlagMemObj,
                                                    int64_t* blockFlagCounter,

                                                    void* shmemDispatchOutTokMemObj,
                                                    void* shmemOutIndicesMemObj,
                                                    void* shmemDispatchOutWeightsMemObj,
                                                    void* nodeRecvTokenNumMemObj,

                                                    int64_t* destPeTokenCounter,
                                                    void* dispTokOffsetMemObj,
                                                    int64_t* interNodeBlocksBarrier,
                                                    void* recvTokenNumMemObj,

                                                    void* dispTokIdToSrcTokIdMemObj,

                                                    int64_t* dispatchGridBarrier,
                                                    int64_t* combineGridBarrier,
                                                    int64_t* totalRecvTokenNum,
                                                    int64_t* crossDeviceBarrierFlag
) {
  int blockId = blockIdx.x;
  if (blockId < rdmaBlockNum) {
    DispatchInterNodeLLSendDCU(
                            rank,
                            num_ranks,
                            gpuPerNode,
                            numExpertPerToken,
                            numExpertPerRank,
                            num_tokens,

                            curRankNumToken,
                            hiddenDim,
                            rdmaBlockNum,

                            tokenIndices,
                            dispDestTokIdMap,
                            interNodeDispSendMap,
                            blockFlagCounter,

                            numQpPerPe,

                            scalesBuf,
                            scaleDim,
                            scaleTypeSize,
                            token_bytes,

                            shmemStagingTokMemObj,
                            shmemDispatchInpTokMemObj,
                            interNodeChunkFlagMemObj,
                            interNodeBlocksBarrier,
                            nodeRecvTokenNumMemObj
                          );

    DispatchInterNodeLLRecv(
                            rank,
                            num_ranks,
                            gpuPerNode,
                            numExpertPerToken,
                            numExpertPerRank,
                            num_tokens,
                            hiddenDim,

                            rdmaBlockNum,

                            destPeTokenCounter,

                            interNodeDispDestTokIdMap,

                            scalesBuf,
                            scaleDim,
                            scaleTypeSize,
                            token_bytes,
                            shmemOutScalesMemObj,

                            interNodeChunkFlagMemObj,
                            nodeRecvTokenNumMemObj,

                            shmemDispatchInpTokMemObj,
                            shmemDispatchOutTokMemObj,
                            shmemOutIndicesMemObj,
                            shmemDispatchOutWeightsMemObj,
                            dispTokIdToSrcTokIdMemObj,
                            dispTokOffsetMemObj
                        );
  }else{
      DispatchIntraNode(
                      rank,
                      num_ranks,
                      gpuPerNode,
                      numExpertPerToken,
                      numExpertPerRank,
                      num_tokens,

                      curRankNumToken,
                      hiddenDim,
                      rdmaBlockNum,

                      inpTokenBuf,
                      tokenIndices,
                      weightsBuf,

                      dispDestTokIdMap,
                      destPeTokenCounter,

                      scalesBuf,
                      scaleDim,
                      scaleTypeSize,
                      token_bytes,
                      shmemOutScalesMemObj,
                      // shmem
                      dispTokOffsetMemObj,
                      shmemDispatchOutTokMemObj,
                      shmemOutIndicesMemObj,
                      shmemDispatchOutWeightsMemObj,
                      dispTokIdToSrcTokIdMemObj
                    );
  }

  DispatchSync(
              rank,
              num_ranks,
              gpuPerNode,
              numExpertPerToken,
              numExpertPerRank,
              num_tokens,

              curRankNumToken,
              hiddenDim,

              dispatchGridBarrier,
              destPeTokenCounter,
              totalRecvTokenNum,
              crossDeviceBarrierFlag,
              combineGridBarrier,

              recvTokenNumMemObj,
              dispTokOffsetMemObj
              );
}

__global__ __launch_bounds__(1024, 1) void EpDispatchConvertDispatchOutput(
                                                  int rank,
                                                  int numExpertPerRank,
                                                  int numExpertPerToken,
                                                  int maxNumInpTokenPerRank,
                                                  int worldSize,
                                                  int hiddenDim,
                                                  int maxTokenTypeSize,

                                                  const void* dispatchOutX,
                                                  const void* dispatchOutTopkIdx,
                                                  const void* dispTokIdToSrcTokIdMemObj,
                                                  const index_t* totalRecvTokenNum,

                                                  void* packedRecvX,
                                                  int* packedRecvCount,
                                                  int* packedRecvSrcInfo,
                                                  int64_t* dispTokToEpSlotMap,
                                                  int scaleDim,
                                                  int scaleTypeSize,
                                                  int token_bytes,
                                                  void* shmemOutScalesMemObj,
                                                  uint8_t* packed_recv_x_scales_ptr
                                                  ) {
  const int thdId = threadIdx.x;
  const int warpId = thdId / warpSize;
  const int laneId = thdId & (warpSize - 1);
  const int warpNum = blockDim.x / warpSize;

  const int globalWarpId = blockIdx.x * warpNum + warpId;
  const int globalWarpNum = gridDim.x * warpNum;

  const int topk = numExpertPerToken;

  const int64_t maxNumTokenPerRank = maxNumInpTokenPerRank;
  const int64_t maxTokensPerExpert =
      static_cast<int64_t>(worldSize) * maxNumInpTokenPerRank;
  const size_t hiddenBytes = static_cast<size_t>(hiddenDim) * token_bytes;
  const size_t scaleBytes = static_cast<size_t>(scaleDim) * scaleTypeSize;

  const auto* topkIdx = reinterpret_cast<const index_t*>(dispatchOutTopkIdx);
  const auto* dispatchSrcTokenPos = reinterpret_cast<const index_t*>(dispTokIdToSrcTokIdMemObj);
  uint8_t* packedRecvXUin8_t = reinterpret_cast<uint8_t*>(packedRecvX);

  const int64_t totalTokens = static_cast<int64_t>(totalRecvTokenNum[0]);
  for (int i = globalWarpId; i < totalTokens * topk; i += globalWarpNum) {
    auto tokenIdx = i / topk;
    const index_t expertId = __ldg(topkIdx + i);

    const auto localExpert = expertId - rank * numExpertPerRank;
    if (localExpert < 0 || localExpert >= numExpertPerRank) {
      if (laneId == 0) {
        dispTokToEpSlotMap[i] = static_cast<int64_t>(-1);
      }
      continue;
    }

    uint32_t idx = 0;
    if (laneId == 0) {
      idx = atomicAdd(packedRecvCount + localExpert, 1u);
    }
    idx = __shfl(idx, 0);

    const uint64_t linearIndex =
        static_cast<uint64_t>(localExpert) * maxTokensPerExpert + idx;

    if (laneId == 0) {
      packedRecvSrcInfo[linearIndex] = dispatchSrcTokenPos[tokenIdx];
      dispTokToEpSlotMap[i] = linearIndex;
    }

    const size_t dstOffset = static_cast<size_t>(linearIndex) * hiddenBytes;
    const size_t srcOffset = static_cast<size_t>(tokenIdx) * hiddenBytes;
    const uint8_t* srcBytes = reinterpret_cast<const uint8_t*>(dispatchOutX) + srcOffset;
    uint8_t* dstBytes = packedRecvXUin8_t + dstOffset;
    WarpCopy<uint8_t, 7>(
                        dstBytes,
                        srcBytes,
                        hiddenBytes);

    if (packed_recv_x_scales_ptr != nullptr && scaleDim > 0) {
      const size_t dstScaleOffset = static_cast<size_t>(linearIndex) * scaleBytes;
      const size_t srcScaleOffset = static_cast<size_t>(tokenIdx) * scaleBytes;
      const uint8_t* srcScaleBytes = reinterpret_cast<const uint8_t*>(shmemOutScalesMemObj) + srcScaleOffset;
      uint8_t* dstScaleBytes = packed_recv_x_scales_ptr + dstScaleOffset;
      WarpCopy<uint8_t, 4>(
                          dstScaleBytes,
                          srcScaleBytes,
                          scaleBytes);
      }
    }
}

// ********************************** Combine
__global__ __launch_bounds__(1024, 1) void CombineConvertCombineInput(
                                                int hiddenDim,
                                                int TokenTypeSize,  // 2
                                                int topk,
                                                int numExpertPerRank,

                                                void* packedRecvX_void,

                                                float* topkWeights,

                                                index_t* totalRecvTokenNum,

                                                int32_t* packedRecvCount,

                                                int64_t* dispTokToEpSlotMap,

                                                void* shmemCombineInpTokMemObj
) {
  __hip_bfloat16* packedRecvX = reinterpret_cast<__hip_bfloat16*>(packedRecvX_void);

  const int thdId = threadIdx.x;
  const int warpId = thdId / warpSize;
  const int laneId = thdId & (warpSize - 1);

  const int64_t hiddenBytes = hiddenDim * TokenTypeSize;

  const int kElemsPerVec = 8;
  const int64_t hiddenVecs = hiddenDim / kElemsPerVec;

  const int64_t totalTokens = static_cast<int64_t>(totalRecvTokenNum[0]);
  const int numBlocks = gridDim.x;  // 80


  if (thdId < numExpertPerRank) {
    packedRecvCount[thdId] = 0;
  }

  for (int64_t tokenIdx = blockIdx.x; tokenIdx < totalTokens; tokenIdx += numBlocks) {
    uint64_t slots[MAX_EXPERTS_PER_TOKEN];
    float weights[MAX_EXPERTS_PER_TOKEN];

    uint8_t* out = reinterpret_cast<uint8_t*>(shmemCombineInpTokMemObj) + tokenIdx * hiddenBytes;

    for (int k = 0; k < topk; ++k) {
      slots[k] = dispTokToEpSlotMap[tokenIdx * topk + k];
      weights[k] = topkWeights ? topkWeights[tokenIdx * topk + k] : 1.0f;
    }

    for (int vecIdx = thdId; vecIdx < hiddenVecs; vecIdx += blockDim.x) {
      float accum[kElemsPerVec] = {0.0f};

      // Accumulate contributions from all valid experts
      for (int k = 0; k < topk; ++k) {
        if (slots[k] != static_cast<uint64_t>(-1)) {
          const __hip_bfloat16* srcRow = packedRecvX + slots[k] * hiddenDim;
          int4 srcVec = reinterpret_cast<const int4*>(srcRow)[vecIdx];
          const __hip_bfloat16* srcElems = reinterpret_cast<const __hip_bfloat16*>(&srcVec);
          for (int e = 0; e < kElemsPerVec; ++e) {
            accum[e] += static_cast<float>(srcElems[e]) * weights[k];
          }
        }
      }

      // Convert back to T and store
      int4 outVec;
      __hip_bfloat16* outElems = reinterpret_cast<__hip_bfloat16*>(&outVec);
      for (int e = 0; e < kElemsPerVec; ++e) {
        outElems[e] = static_cast<__hip_bfloat16>(accum[e]);
      }
      reinterpret_cast<int4*>(out)[vecIdx] = outVec;
    }
  }
}

__global__ __launch_bounds__(1024, 1) void CombineSyncBarrier(
                                    int rank,
                                    int gpuPerNode,
                                    int64_t* crossDeviceBarrierFlag,
                                    void* crossDeviceBarrierMemObj
) {
  const int thdId = threadIdx.x;
  const int warpId = thdId / warpSize;
  const int laneId = thdId & (warpSize - 1);
  int myNode = rank / gpuPerNode;

  uint64_t barrierFlag = 0;
  if (laneId == 0) {
    barrierFlag = AtomicLoadRelaxed(crossDeviceBarrierFlag);
  }
  barrierFlag = __shfl(barrierFlag, 0);
  uint64_t* localBarrierPtr = reinterpret_cast<uint64_t*>(crossDeviceBarrierMemObj);
  if (laneId < gpuPerNode) {
    int destPe = myNode * gpuPerNode + laneId;
    AtomicStoreRelaxedSystem(
        internode::get_p2p_ptr_uint64_t(crossDeviceBarrierMemObj, rank, destPe) + rank,
        barrierFlag);
    while (AtomicLoadRelaxedSystem(localBarrierPtr + destPe) != barrierFlag) {
    }
  }
}


// ========================================  Combine  ==================================
__forceinline__ __device__ void CombineInterNodeLL(
                                                        int rank,
                                                        int num_ranks,
                                                        int gpuPerNode,
                                                        int numExpertPerToken,
                                                        int numExpertPerRank,
                                                        int num_tokens,

                                                        int curRankNumToken,
                                                        int hiddenDim,
                                                        int rdmaBlockNum,
                                                        int numQpPerPe,


                                                        int64_t* interNodeChunkFlagCombine,
                                                        int64_t* interNodeBlocksBarrier,
                                                        int64_t* crossDeviceBarrierFlag,

                                                        void* interNodeChunkFlagMemObj,

                                                        int64_t* interNodeDispDestTokIdMap,

                                                        void* shmemCombineInpTokMemObj,
                                                        //
                                                        // void* shmemStagingTokMemObj,
                                                        void* shmemCombineReduceLocalNodeMemObj,
                                                        void* shmemCombineRecvMemObj,

                                                        void* crossDeviceBarrierMemObj
                                                      ) {
  using TokT = __hip_bfloat16;
  int token_bytes = 2;
  int maxNumInpTokenPerRank = num_tokens;
  int MaxNumTokensToRecv = num_ranks * num_tokens;
  int MaxNumTokensToRecvPerRank = maxNumInpTokenPerRank;

  int thdId = threadIdx.x;
  int thdNum = blockDim.x;
  int laneId = threadIdx.x & (warpSize - 1);
  int warpId = thdId / warpSize;
  int warpNum = blockDim.x / warpSize;
  int blockNum = gridDim.x;
  int blockId = blockIdx.x;
  int globalThdId = blockIdx.x * blockDim.x + threadIdx.x;
  int globalThdNum = gridDim.x * blockDim.x;
  int globalWarpId = blockIdx.x * warpNum + warpId;
  int globalWarpNum = gridDim.x * warpNum;
  int nullTokenId = num_ranks * MaxNumTokensToRecv;
  int myPe = rank;
  int npes = num_ranks;
  int myNode = myPe / gpuPerNode;
  int nNodes = npes / gpuPerNode;
  assert(numExpertPerToken < warpSize);
  size_t hiddenBytes = hiddenDim * token_bytes;
  size_t indexBytes = numExpertPerToken * sizeof(index_t);
  size_t weightBytes = numExpertPerToken * sizeof(float);
  size_t srcTokenIdBytes = sizeof(index_t);
  size_t combXferBytes = hiddenBytes;
  size_t tokCombXferBytes = hiddenBytes;


  int maxChunkNum = CeilDiv(maxNumInpTokenPerRank, warpSize);
  uint64_t* chunkFlag = reinterpret_cast<uint64_t*>(interNodeChunkFlagMemObj);

  extern __shared__ char sharedMem[];
  TokT** srcPtrs = reinterpret_cast<TokT**>(sharedMem) + warpId * numExpertPerToken;
  // uint8_t* stagingPtr = reinterpret_cast<uint8_t*>(shmemStagingTokMemObj);
  uint8_t* stagingPtr = reinterpret_cast<uint8_t*>(shmemCombineReduceLocalNodeMemObj);

  int rdmaWarpNum = rdmaBlockNum * warpNum;
  for (int n = 0; n < (nNodes - 1); n++) {
    int node = (myNode + n + 1) % nNodes;

    uint64_t nodeCount = maxChunkNum * warpSize;

    int warpsPerToken = 4;
    int hiddenDimPerWarp = (hiddenDim + warpsPerToken - 1) / warpsPerToken;

    for (int i = globalWarpId; i < (nodeCount * warpsPerToken); i += rdmaWarpNum) {
      int tokenId = i / warpsPerToken;
      int k = tokenId / warpSize;
      int startTokenIdx = k * warpSize;
      uint64_t thisChunkTokenNum = chunkFlag[node * maxChunkNum + k];
      thisChunkTokenNum -= (thisChunkTokenNum > 0) ? 1 : 0;
      if ((tokenId - startTokenIdx) < thisChunkTokenNum) {

        int inTokenPartId = i % warpsPerToken;
        int hiddenDimOffset = inTokenPartId * hiddenDimPerWarp;
        int hiddenDimSize =
            max(0, min(hiddenDim - hiddenDimOffset, hiddenDimPerWarp));

        int globalTokenId = node * MaxNumTokensToRecvPerRank + tokenId;

        if (laneId < numExpertPerToken) {
          srcPtrs[laneId] = nullptr;
          index_t destTokId =
              interNodeDispDestTokIdMap[globalTokenId * numExpertPerToken + laneId];
          index_t destPe = destTokId / MaxNumTokensToRecv;
          index_t destNode = destPe / gpuPerNode;
          if (destNode == myNode) {
            index_t destLocalTokId = destTokId - destPe * MaxNumTokensToRecv;

            srcPtrs[laneId] = internode::get_p2p_ptr_bf16(shmemCombineInpTokMemObj, rank, destPe) +
                                   destLocalTokId * hiddenDim + hiddenDimOffset;
          }
        }

        WarpAccum<TokT, 4>(
            reinterpret_cast<TokT*>(stagingPtr + globalTokenId * tokCombXferBytes) +
                hiddenDimOffset,
            srcPtrs,
            nullptr,
            numExpertPerToken,
            hiddenDimSize
        );
      }

      index_t finished = 0;
      if (laneId == 0)
        finished = atomicAddInt64(&interNodeChunkFlagCombine[node * maxChunkNum + k], 1);
      finished = __shfl(finished, 0);
      if ((finished + 1) >= (warpsPerToken * warpSize)) {

        if (laneId == 0) {
          __hip_atomic_store(reinterpret_cast<uint64_t*>(interNodeChunkFlagMemObj) + node * maxChunkNum + k,
                               uint64_t{0},
                              __ATOMIC_SEQ_CST,
                              __HIP_MEMORY_SCOPE_SYSTEM);

          __hip_atomic_store(interNodeChunkFlagCombine + node * maxChunkNum + k,
                            int64_t{0},
                            __ATOMIC_RELAXED,
                            __HIP_MEMORY_SCOPE_SYSTEM);

        }

        int proxyPe = node * gpuPerNode + (rank % gpuPerNode);
        int qpId = k % numQpPerPe;

        uint8_t* dest_base_ptr = reinterpret_cast<uint8_t*>(shmemCombineRecvMemObj);
        int64_t dest_offset =  ((myNode + nNodes) * MaxNumTokensToRecvPerRank + startTokenIdx) *
                                  tokCombXferBytes;
        uint8_t* dest_ptr = dest_base_ptr + dest_offset;

        uint8_t* src_base_ptr = reinterpret_cast<uint8_t*>(shmemCombineReduceLocalNodeMemObj);
        int64_t src_offset =  (node * MaxNumTokensToRecvPerRank + startTokenIdx) * tokCombXferBytes;
        uint8_t* src_ptr = src_base_ptr + src_offset;

        internode_ll_putmem_nbi((void*)dest_ptr,
                                (void*)src_ptr,
                                num_ranks,
                                proxyPe,
                                qpId,
                                thisChunkTokenNum * tokCombXferBytes
                              );

      }
    }
  }

  // Ensure all prior writes (in particular zeroing interNodeChunkFlagMemObj) are visible
  // to other nodes before participating in the cross-device barrier, so a remote node
  // never observes a non-zero flag that is subsequently overwritten with zero
  __threadfence_system();

  int finishedWarp = 0;
  uint64_t barrierFlag = 0;
  if (laneId == 0) {
    finishedWarp = atomicAddInt64(&interNodeBlocksBarrier[0], 1);
    barrierFlag = AtomicLoadRelaxed(crossDeviceBarrierFlag);
  }
  finishedWarp = __shfl(finishedWarp, 0);
  barrierFlag = __shfl(barrierFlag, 0);

  if ((finishedWarp + 1) == (rdmaBlockNum * warpNum)) {
    for(int node_idx=0;node_idx < nNodes;node_idx++){
      if(node_idx==myNode) continue;
      int proxyPe = node_idx * gpuPerNode + (rank % gpuPerNode);
      for (int i = 0; i < numQpPerPe; i++) {
        int64_t* dest_signal_ptr = reinterpret_cast<int64_t*>(crossDeviceBarrierMemObj) +
                                    rank;
        if(laneId==0){
          internode_ll_long_atomic_add(
                                dest_signal_ptr,
                                1,
                                num_ranks,
                                proxyPe,
                                i
                              );
        }
      }

    }

    __threadfence_system();

    if (laneId == 0) interNodeBlocksBarrier[0] = 0;
    uint64_t* localBarrierPtr = reinterpret_cast<uint64_t*>(crossDeviceBarrierMemObj);
    if ((laneId < nNodes) && (laneId != myNode)) {
      int proxyPe = laneId * gpuPerNode + (rank % gpuPerNode);
      long long int start_time = wall_clock64();
      while (AtomicLoadRelaxedSystem(&localBarrierPtr[proxyPe]) !=
             (barrierFlag * numQpPerPe)) {
        if ((clock64() - start_time) > KERNEL_TIMEOUT_CYCLES) {
          printf("Mori_EP Error: CombineInterNodeLL Timeout waiting for RDMA data from node: %d; barrierFlag: %lu\n", laneId, barrierFlag);
          break;
        }
      }
    }
  }
}

__forceinline__ __device__ void CombineIntraNodeLL(
                                                        int rank,
                                                        int num_ranks,
                                                        int gpuPerNode,
                                                        int numExpertPerToken,
                                                        int numExpertPerRank,
                                                        int num_tokens,

                                                        int curRankNumToken,
                                                        int hiddenDim,
                                                        int rdmaBlockNum,

                                                        int64_t* dispDestTokIdMap,

                                                        void* shmemCombineInpTokMemObj,
                                                        // void* shmemStagingTokMemObj
                                                        void* shmemCombineRecvMemObj
                                                      ) {
  using TokT = __hip_bfloat16;
  size_t token_bytes = 2;
  size_t maxNumInpTokenPerRank = num_tokens;
  size_t MaxNumTokensToRecv = num_ranks * num_tokens;
  int MaxNumTokensToRecvPerRank = maxNumInpTokenPerRank;

  int thdId = threadIdx.x;
  int thdNum = blockDim.x;
  int laneId = threadIdx.x & (warpSize - 1);
  int warpId = thdId / warpSize;
  int warpNum = blockDim.x / warpSize;
  int blockNum = gridDim.x;
  int blockId = blockIdx.x;
  int globalThdId = blockIdx.x * blockDim.x + threadIdx.x;
  int globalThdNum = gridDim.x * blockDim.x;
  int globalWarpId = blockIdx.x * warpNum + warpId;
  int globalWarpNum = gridDim.x * warpNum;
  int nullTokenId = num_ranks * MaxNumTokensToRecv;
  int myPe = rank;
  int npes = num_ranks;
  int myNode = myPe / gpuPerNode;
  int nNodes = npes / gpuPerNode;
  assert(numExpertPerToken < warpSize);
  size_t hiddenBytes = hiddenDim * token_bytes;
  size_t indexBytes = numExpertPerToken * sizeof(index_t);
  size_t weightBytes = numExpertPerToken * sizeof(float);
  size_t srcTokenIdBytes = sizeof(index_t);
  size_t combXferBytes = hiddenBytes;
  size_t tokCombXferBytes = hiddenBytes;

  // Distribute tokens evenly to all blocks
  int blockOffset = rdmaBlockNum;
  int hslBlockNum = blockNum - rdmaBlockNum;
  int hslWarpNum = hslBlockNum * warpNum;

  extern __shared__ char sharedMem[];
  TokT** srcPtrs = reinterpret_cast<TokT**>(sharedMem) + warpId * numExpertPerToken;
  uint8_t* stagingPtr = reinterpret_cast<uint8_t*>(shmemCombineRecvMemObj) +
                        (nNodes + myNode) * MaxNumTokensToRecvPerRank * tokCombXferBytes;

  index_t warpsPerToken = (hslWarpNum + curRankNumToken - 1) / curRankNumToken;
  index_t hiddenDimPerWarp = (hiddenDim + warpsPerToken - 1) / warpsPerToken;

  for (int i = globalWarpId - blockOffset * warpNum; i < (curRankNumToken * warpsPerToken);
       i += hslWarpNum) {
    index_t tokenId = i / warpsPerToken;
    index_t inTokenPartId = i % warpsPerToken;
    index_t hiddenDimOffset = inTokenPartId * hiddenDimPerWarp;
    index_t hiddenDimSize =
        max(0, min(hiddenDim - hiddenDimOffset, hiddenDimPerWarp));

    if (laneId < numExpertPerToken) {
      srcPtrs[laneId] = nullptr;
      index_t destTokId = dispDestTokIdMap[tokenId * numExpertPerToken + laneId];
      index_t destPe = destTokId / MaxNumTokensToRecv;
      index_t destNode = destPe / gpuPerNode;
      if (destNode == myNode) {
        index_t destLocalTokId = destTokId - destPe * MaxNumTokensToRecv;
        srcPtrs[laneId] = internode::get_p2p_ptr_bf16(shmemCombineInpTokMemObj, rank, destPe) +
                                    destLocalTokId * hiddenDim + hiddenDimOffset;
      }
    }
    WarpAccum<TokT, 4>(
        reinterpret_cast<TokT*>(stagingPtr + tokenId * tokCombXferBytes) + hiddenDimOffset,
        srcPtrs,
        nullptr,
        numExpertPerToken,
        hiddenDimSize);
  }
}

__global__ __launch_bounds__(1024, 1) void EpCombineInterNodeV1KernelLowLatency(
                                                    int rank,
                                                    int num_ranks,
                                                    int gpuPerNode,
                                                    int numExpertPerToken,
                                                    int numExpertPerRank,
                                                    int num_tokens,
                                                    //
                                                    int curRankNumToken,
                                                    int hiddenDim,
                                                    int rdmaBlockNum,
                                                    int numQpPerPe,

                                                    int64_t* interNodeChunkFlagCombine,
                                                    int64_t* interNodeBlocksBarrier,
                                                    int64_t* crossDeviceBarrierFlag,
                                                    int64_t* dispDestTokIdMap,

                                                    void* interNodeChunkFlagMemObj,
                                                    int64_t* interNodeDispDestTokIdMap,
                                                    void* shmemCombineInpTokMemObj,
                                                    void* shmemCombineReduceLocalNodeMemObj,
                                                    void* shmemCombineRecvMemObj,
                                                    void* crossDeviceBarrierMemObj
) {
  int blockId = blockIdx.x;
  if (blockId < rdmaBlockNum) {
    CombineInterNodeLL(
                    rank,
                    num_ranks,
                    gpuPerNode,
                    numExpertPerToken,
                    numExpertPerRank,
                    num_tokens,

                    curRankNumToken,
                    hiddenDim,
                    rdmaBlockNum,
                    numQpPerPe,

                    interNodeChunkFlagCombine,
                    interNodeBlocksBarrier,
                    crossDeviceBarrierFlag,

                    interNodeChunkFlagMemObj,
                    interNodeDispDestTokIdMap,

                    shmemCombineInpTokMemObj,
                    shmemCombineReduceLocalNodeMemObj,
                    shmemCombineRecvMemObj,
                    crossDeviceBarrierMemObj
                  );
  } else {
    CombineIntraNodeLL(
                        rank,
                        num_ranks,
                        gpuPerNode,
                        numExpertPerToken,
                        numExpertPerRank,
                        num_tokens,

                        curRankNumToken,
                        hiddenDim,
                        rdmaBlockNum,

                        dispDestTokIdMap,

                        shmemCombineInpTokMemObj,
                        shmemCombineRecvMemObj
                    );
  }
}


__global__ __launch_bounds__(1024, 1) void CombineAll(
                            int rank,
                            int num_ranks,
                            int gpuPerNode,
                            int numExpertPerToken,
                            int numExpertPerRank,
                            int num_tokens,

                            int curRankNumToken,
                            int hiddenDim,

                            int64_t* totalRecvTokenNum,
                            int64_t* blockFlagCounter,

                            int64_t* tokenIndices,

                            int64_t* interNodeDispSendMap,

                            void* shmemCombineRecvMemObj,
                            void* shmemCombineOutTokMemObj
                        ) {
  using TokT = __hip_bfloat16;
  size_t token_bytes = 2;
  size_t maxNumInpTokenPerRank = num_tokens;  // 1
  size_t MaxNumTokensToRecv = num_ranks * num_tokens;  // 16
  int MaxNumTokensToRecvPerRank = maxNumInpTokenPerRank;   // 1

  int thdId = threadIdx.x;
  int thdNum = blockDim.x;
  int laneId = threadIdx.x & (warpSize - 1);
  int warpId = thdId / warpSize;
  int warpNum = blockDim.x / warpSize;
  int blockNum = gridDim.x;
  int blockId = blockIdx.x;
  int globalThdId = blockIdx.x * blockDim.x + threadIdx.x;
  int globalThdNum = gridDim.x * blockDim.x;
  int globalWarpId = blockIdx.x * warpNum + warpId;
  int globalWarpNum = gridDim.x * warpNum;
  int nullTokenId = num_ranks * MaxNumTokensToRecv;
  int myPe = rank;
  int npes = num_ranks;
  int myNode = myPe / gpuPerNode;
  int nNodes = npes / gpuPerNode;
  assert(numExpertPerToken < warpSize);
  size_t hiddenBytes = hiddenDim * token_bytes;
  size_t indexBytes = numExpertPerToken * sizeof(index_t);
  size_t weightBytes = numExpertPerToken * sizeof(float);
  size_t srcTokenIdBytes = sizeof(index_t);
  size_t combXferBytes = hiddenBytes;
  size_t tokCombXferBytes = hiddenBytes;

  if (globalWarpId == 0) {
    if (laneId == 0) totalRecvTokenNum[0] = 0;
    if (laneId < nNodes) blockFlagCounter[laneId] = 0;
  }
  if (curRankNumToken == 0) return;

  extern __shared__ char sharedMem[];
  TokT** srcPtrs = reinterpret_cast<TokT**>(sharedMem) + warpId * numExpertPerToken;
  uint8_t* stagingPtr = reinterpret_cast<uint8_t*>(shmemCombineRecvMemObj) +
                        nNodes * MaxNumTokensToRecvPerRank * combXferBytes;

  index_t warpsPerToken = (globalWarpNum + curRankNumToken - 1) / curRankNumToken;
  index_t hiddenDimPerWarp = (hiddenDim + warpsPerToken - 1) / warpsPerToken;   //  1

  for (int i = globalWarpId; i < (curRankNumToken * warpsPerToken); i += globalWarpNum) {
    index_t tokenId = i / warpsPerToken;
    index_t inTokenPartId = i % warpsPerToken;
    index_t hiddenDimOffset = inTokenPartId * hiddenDimPerWarp;
    index_t hiddenDimSize =
        max(0, min(hiddenDim - hiddenDimOffset, hiddenDimPerWarp));

    int lanePe = -1, laneNode = -1;
    if (laneId < numExpertPerToken) {
      lanePe = (tokenIndices[tokenId * numExpertPerToken + laneId] / numExpertPerRank);
      laneNode = lanePe / gpuPerNode;
    }

    if (laneId < nNodes) {
      srcPtrs[laneId] = nullptr;
    }
    for (int n = 0; n < nNodes; n++) {
      if (__any(laneNode == n) && (laneId == 0)) {
        int mappedId = (n == myNode) ? tokenId : interNodeDispSendMap[nNodes * tokenId + n];
        uint8_t* base =
            stagingPtr + (n * MaxNumTokensToRecvPerRank + mappedId) * combXferBytes;
        srcPtrs[n] = reinterpret_cast<TokT*>(base) + hiddenDimOffset;
      }
    }

    WarpAccum<TokT, 4>(reinterpret_cast<TokT*>(shmemCombineOutTokMemObj) +
                              tokenId * hiddenDim + hiddenDimOffset,
                          srcPtrs,
                          nullptr,
                          nNodes,
                          hiddenDimSize
                        );
  }
}


void dispatch(const LowLatencyLayoutMori& layout,
              void* packed_recv_x, void* packed_recv_x_scales,
              int* packed_recv_src_info, int* packed_recv_count,
              const void* x, const void* x_scales,
              int64_t* topk_idx, float* topk_weights,
              int64_t* disp_dest_tok_id_map, int64_t* inter_node_disp_dest_tok_id_map,
              int64_t* inter_node_disp_send_map, index_t* block_flag_counter,
              index_t* dest_pe_token_counter, int64_t* inter_node_blocks_barrier,
              index_t* total_recv_token_num, int64_t* cross_device_barrier_flag,
              int64_t* dispatch_grid_barrier, int64_t* combine_grid_barrier,
              int64_t* disp_tok_to_ep_slot_map,
              int rank, int num_ranks, int gpu_per_node,
              int num_topk, int num_local_experts,
              int num_tokens, int hidden, int num_max_dispatch_tokens_per_rank,
              int scale_dim, int scale_type_size, int token_bytes,
              int num_qps_per_rank, hipStream_t stream) {
    EpDispatchCopyToStaging<<<64, 8 * 64, 65536, stream>>>(
        rank, num_ranks, gpu_per_node, num_topk, num_local_experts,
        num_tokens, num_tokens, hidden,
        const_cast<void*>(x),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(x_scales)),
        scale_dim, scale_type_size, token_bytes,
        topk_idx, topk_weights, layout.shmemStagingTokMemObj);

    EpDispatchInterNodeV1KernelLowLatency<<<80, 8 * 64, 65536, stream>>>(
        rank, num_ranks, gpu_per_node, num_topk, num_local_experts,
        num_tokens, num_tokens, hidden, 16, num_qps_per_rank,
        const_cast<void*>(x), topk_idx, topk_weights,
        disp_dest_tok_id_map, inter_node_disp_dest_tok_id_map, inter_node_disp_send_map,
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(x_scales)),
        scale_dim, scale_type_size, token_bytes, layout.shmemOutScalesMemObj,
        layout.shmemStagingTokMemObj, layout.shmemDispatchInpTokMemObj,
        layout.interNodeChunkFlagMemObj, block_flag_counter,
        layout.shmemDispatchOutTokMemObj, layout.shmemOutIndicesMemObj,
        layout.shmemDispatchOutWeightsMemObj, layout.nodeRecvTokenNumMemObj,
        dest_pe_token_counter, layout.dispTokOffsetMemObj,
        inter_node_blocks_barrier, layout.recvTokenNumMemObj,
        layout.dispTokIdToSrcTokIdMemObj, dispatch_grid_barrier,
        combine_grid_barrier, total_recv_token_num, cross_device_barrier_flag);

    EpDispatchConvertDispatchOutput<<<80, 8 * 64, 65536, stream>>>(
        rank, num_local_experts, num_topk, num_max_dispatch_tokens_per_rank,
        num_ranks, hidden, token_bytes, layout.shmemDispatchOutTokMemObj,
        layout.shmemOutIndicesMemObj, layout.dispTokIdToSrcTokIdMemObj,
        total_recv_token_num, packed_recv_x, packed_recv_count,
        packed_recv_src_info, disp_tok_to_ep_slot_map,
        scale_dim, scale_type_size, token_bytes, layout.shmemOutScalesMemObj,
        static_cast<uint8_t*>(packed_recv_x_scales));
}

void combine(const LowLatencyLayoutMori& layout,
             void* packed_recv_x, int64_t* topk_idx, float* topk_weights,
             int64_t* inter_node_chunk_flag_combine,
             int64_t* inter_node_blocks_barrier, int64_t* cross_device_barrier_flag,
             int64_t* disp_dest_tok_id_map, int64_t* inter_node_disp_dest_tok_id_map,
             index_t* total_recv_token_num, index_t* block_flag_counter,
             int64_t* inter_node_disp_send_map, int* packed_recv_count,
             int64_t* disp_tok_to_ep_slot_map,
             int rank, int num_ranks, int gpu_per_node,
             int num_topk, int num_local_experts,
             int num_tokens, int hidden, int num_max_dispatch_tokens_per_rank,
             int num_qps_per_rank, hipStream_t stream) {
    CombineConvertCombineInput<<<80, 8 * 64, 65536, stream>>>(
        hidden, 2, num_topk, num_local_experts, packed_recv_x,
        static_cast<float*>(layout.shmemDispatchOutWeightsMemObj),
        total_recv_token_num, packed_recv_count, disp_tok_to_ep_slot_map,
        layout.shmemCombineInpTokMemObj);

    CombineSyncBarrier<<<1, warpSize, 65536, stream>>>(
        rank, gpu_per_node, cross_device_barrier_flag, layout.crossDeviceBarrierMemObj);

    EpCombineInterNodeV1KernelLowLatency<<<80, 8 * 64, 65536, stream>>>(
        rank, num_ranks, gpu_per_node, num_topk, num_local_experts,
        num_max_dispatch_tokens_per_rank, num_tokens, hidden, 16, num_qps_per_rank,
        inter_node_chunk_flag_combine, inter_node_blocks_barrier, cross_device_barrier_flag,
        disp_dest_tok_id_map, layout.interNodeChunkFlagMemObj,
        inter_node_disp_dest_tok_id_map, layout.shmemCombineInpTokMemObj,
        layout.shmemCombineReduceLocalNodeMemObj, layout.shmemCombineRecvMemObj,
        layout.crossDeviceBarrierMemObj);

    CombineAll<<<80, 8 * 64, 65536, stream>>>(
        rank, num_ranks, gpu_per_node, num_topk, num_local_experts,
        num_max_dispatch_tokens_per_rank, num_tokens, hidden,
        total_recv_token_num, block_flag_counter, topk_idx,
        inter_node_disp_send_map, layout.shmemCombineRecvMemObj,
        layout.shmemCombineOutTokMemObj);
}

} // namespace moriep

} // namespace deep_ep
