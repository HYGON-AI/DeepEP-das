// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <hip/hip_runtime.h>
#include <hsa/hsa_ext_gpu.h>

hipError_t p2pExportInterNodeBuffer(void *ptr, size_t size, hsa_ext_rpc_memory_t *rpc_handle);
hipError_t p2pImportInterNodeBuffer(const hsa_ext_rpc_memory_t *rpc_handle, int device_id,
                                    void **mapped_ptr);
hipError_t p2pFreeInterNodeBuffer(void *mapped_ptr);
