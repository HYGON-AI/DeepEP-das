#pragma once

#include <algorithm>
#include <cstdint>

namespace deep_ep {

// RDMA buffer sizes for the two rcSHMEM symmetric heaps.
//   send -> HDP heap (source of RDMA puts)
//   recv -> XDP heap (destination of RDMA writes)
struct RDMABytes {
    int64_t send = 0;
    int64_t recv = 0;

    RDMABytes() = default;
    RDMABytes(int64_t s, int64_t r) : send(s), recv(r) {}
    explicit RDMABytes(int64_t v) : send(v), recv(v) {}

    bool    empty() const { return send == 0 && recv == 0; }
    int64_t total() const { return send + recv; }

    // Element-wise max. Hidden friend so that unqualified `max(a, b)` finds
    // it through ADL. Deliberately no operator<, which makes std::max(a, b)
    // fail to compile instead of silently comparing pairs lexicographically.
    friend RDMABytes max(const RDMABytes &a, const RDMABytes &b) {
        return RDMABytes(std::max(a.send, b.send), std::max(a.recv, b.recv));
    }
};

} // namespace deep_ep
