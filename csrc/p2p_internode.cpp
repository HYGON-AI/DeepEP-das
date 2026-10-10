// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <cstdint>
#include <cstdlib>

#include "p2p_internode.hpp"

namespace deep_ep::p2p {

namespace {

struct DeviceAgentInfo {
    int64_t bus_id;
    hsa_agent_t agent = {0};
};

hsa_status_t find_device_agent(hsa_agent_t agent, void *data) {
    auto *agent_info = static_cast<DeviceAgentInfo *>(data);
    uint32_t hsa_bdf_id = 0;
    uint32_t hsa_domain_id = 0;
    if (hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_BDFID),
                           &hsa_bdf_id) != HSA_STATUS_SUCCESS ||
        hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_DOMAIN),
                           &hsa_domain_id) != HSA_STATUS_SUCCESS) {
        return HSA_STATUS_SUCCESS;
    }

    const uint32_t hsa_bus = (hsa_bdf_id >> 8) & 0xff;
    const uint32_t hsa_device = (hsa_bdf_id >> 3) & 0x1f;
    const uint32_t hsa_function = hsa_bdf_id & 0x07;
    const uint32_t device_domain = agent_info->bus_id >> 20;
    const uint32_t device_bus = (agent_info->bus_id >> 12) & 0xff;
    const uint32_t device_device = (agent_info->bus_id >> 4) & 0x1f;
    const uint32_t device_function = agent_info->bus_id & 0x07;
    if (hsa_domain_id == device_domain && hsa_bus == device_bus && hsa_device == device_device &&
        hsa_function == device_function) {
        agent_info->agent = agent;
    }
    return HSA_STATUS_SUCCESS;
}

bool get_device_agent(int device_id, hsa_agent_t *agent) {
    char pci_bus_id[] = "00000000:00:00.0";
    if (hipDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), device_id) != hipSuccess)
        return false;

    char hex_bus_id[17] = {};
    int output_index = 0;
    for (int input_index = 0; output_index < static_cast<int>(sizeof(hex_bus_id)) - 1;
         ++input_index) {
        const char value = pci_bus_id[input_index];
        if (value == '.' || value == ':')
            continue;
        if (!((value >= '0' && value <= '9') || (value >= 'A' && value <= 'F') ||
              (value >= 'a' && value <= 'f')))
            break;
        hex_bus_id[output_index++] = value;
    }

    DeviceAgentInfo agent_info = {static_cast<int64_t>(strtoll(hex_bus_id, nullptr, 16))};
    if (hsa_iterate_agents(find_device_agent, &agent_info) != HSA_STATUS_SUCCESS ||
        agent_info.agent.handle == 0)
        return false;
    *agent = agent_info.agent;
    return true;
}

} // namespace

hipError_t p2pExportInterNodeBuffer(void *ptr, size_t size, hsa_ext_rpc_memory_t *rpc_handle) {
    return hsa_ext_rpc_memory_create(ptr, size, rpc_handle) == HSA_STATUS_SUCCESS ? hipSuccess
                                                                                     : hipErrorUnknown;
}

hipError_t p2pImportInterNodeBuffer(const hsa_ext_rpc_memory_t *rpc_handle, int device_id,
                                    void **mapped_ptr) {
    hsa_agent_t agent = {0};
    if (!get_device_agent(device_id, &agent))
        return hipErrorUnknown;
    return hsa_ext_rpc_memory_attach(rpc_handle, 1, &agent, mapped_ptr) == HSA_STATUS_SUCCESS
               ? hipSuccess
               : hipErrorUnknown;
}

hipError_t p2pFreeInterNodeBuffer(void *mapped_ptr) {
    return hsa_ext_rpc_memory_detach(mapped_ptr) == HSA_STATUS_SUCCESS ? hipSuccess : hipErrorUnknown;
}

} // namespace deep_ep::p2p
