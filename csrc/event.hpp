// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <ATen/hip/HIPContext.h>
#include <torch/version.h>
#include "kernels/exception.cuh"

namespace deep_ep {

#if TORCH_VERSION_MAJOR > 2 || (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 11)
using TorchStream = at::cuda::CUDAStream;

inline TorchStream get_current_torch_stream() {
    return at::cuda::getCurrentCUDAStream();
}

inline void set_current_torch_stream(const TorchStream &stream) {
    at::cuda::setCurrentCUDAStream(stream);
}

inline TorchStream make_comm_stream() {
    return c10::cuda::getStreamFromPool(true);
}
#else
using TorchStream = at::hip::HIPStreamMasqueradingAsCUDA;

inline TorchStream get_current_torch_stream() {
    return at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
}

inline void set_current_torch_stream(const TorchStream &stream) {
    at::hip::setCurrentHIPStreamMasqueradingAsCUDA(stream);
}

inline TorchStream make_comm_stream() {
    return at::hip::getStreamFromPoolMasqueradingAsCUDA(true);
}
#endif

struct EventHandle {
    std::shared_ptr<torch::Event> event;

    EventHandle() {
        event = std::make_shared<torch::Event>(torch::kCUDA);
        event->record(get_current_torch_stream());
    }

    explicit EventHandle(const TorchStream &stream) {
        event = std::make_shared<torch::Event>(torch::kCUDA);
        event->record(stream);
    }

    EventHandle(const EventHandle &other) = default;

    void current_stream_wait() const {
        get_current_torch_stream().unwrap().wait(*event);
    }
};

inline torch::Event create_event(const TorchStream &s) {
    auto event = torch::Event(torch::kCUDA);
    event.record(s);
    return event;
}

inline void stream_wait(const TorchStream &s_0, const TorchStream &s_1) {
    EP_HOST_ASSERT(s_0.id() != s_1.id());
    s_0.unwrap().wait(create_event(s_1));
}

inline void stream_wait(const TorchStream &s, const EventHandle &event) {
    s.unwrap().wait(*event.event);
}

} // namespace deep_ep
