# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Legacy hint types and import-compatible wrappers; Buffer routes natively."""

from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable, Optional, Sequence, Tuple, Union


class LowLatencyRouteMode(IntEnum):
    """Internal strategies of the unified layered_develop backend."""

    LEGACY_ENV = -1
    LAYERED_OPT = 0
    DEVELOP_DENSE = 1
    DEVELOP_SPARSE_PEER = 2
    DEVELOP_COMPACT_DISPATCH = 3
    DEVELOP_COMPACT = 4
    # Unified hardware-cost backend. Legacy IDs above remain import-compatible
    # but are no longer emitted by Buffer's production selector.
    DEVELOP_ADAPTIVE = 5


class LowLatencyDemandClass(IntEnum):
    """Human-readable shape classification; not sufficient for selection."""

    BALANCED = 0
    SPARSE_ALL_PEERS = 1
    SPARSE_SUBSET_PEERS = 2


@dataclass(frozen=True)
class LowLatencyPeerLoad:
    """Exact remote demand for one source rank, excluding its local node."""

    remote_peer_record_counts: Tuple[int, ...]
    remote_record_ratio: float
    active_remote_peers: int
    zero_remote_peers: int
    max_peer_to_mean: float
    min_nonzero_peer_to_mean: float

    @classmethod
    def from_counts(cls, counts: Sequence[int], tokens: int) -> "LowLatencyPeerLoad":
        values = tuple(int(value) for value in counts)
        if tokens < 1:
            raise ValueError("tokens must be positive")
        if not values:
            raise ValueError("at least one remote peer is required")
        if any(value < 0 or value > tokens for value in values):
            raise ValueError("each remote peer record count must be in [0, tokens]")
        active = tuple(value for value in values if value > 0)
        mean = sum(values) / len(values)
        # A fully zero remote row has no compact data-plane benefit.  Keep a
        # finite sentinel so rules can reject it without special float logic.
        max_to_mean = max(values) / mean if mean > 0 else float("inf")
        min_to_mean = min(active) / mean if active and mean > 0 else 0.0
        return cls(
            remote_peer_record_counts=values,
            remote_record_ratio=sum(values) / (len(values) * tokens),
            active_remote_peers=len(active),
            zero_remote_peers=len(values) - len(active),
            max_peer_to_mean=max_to_mean,
            min_nonzero_peer_to_mean=min_to_mean,
        )


@dataclass(frozen=True)
class LowLatencyDemandHint:
    """A globally agreed envelope of physical peer-record demand.

    ``max_remote_record_ratio`` is the **worst source rank** in the group;
    compact is admitted only if every source rank meets the policy's saving
    requirement.  ``min_active_remote_peers`` and ``max_zero_remote_peers``
    have the same all-rank meaning.  This avoids a local sparse rank selecting
    compact while its peer uses the dense layout.

    Construct production hints with :meth:`from_global_peer_record_counts`.
    :meth:`from_peer_record_counts` remains useful for diagnostics, but cannot
    unlock Develop unless the caller explicitly supplies a group envelope.
    Missing metadata is also fail-closed to ``LAYERED_OPT`` at the Python
    public API.  ``LEGACY_ENV`` is reserved for direct native/old-handle
    compatibility and must not make an unclassified framework call select a
    generic Develop kernel.
    """

    demand: LowLatencyDemandClass
    max_remote_record_ratio: float
    min_remote_record_ratio: float
    min_active_remote_peers: int
    max_active_remote_peers: int
    max_zero_remote_peers: int
    max_peer_to_mean: float
    min_nonzero_peer_to_mean: float
    globally_agreed: bool = False
    peer_loads: Tuple[LowLatencyPeerLoad, ...] = ()

    @property
    def remote_record_ratio(self) -> float:
        """Compatibility alias: selection always uses the worst-rank ratio."""
        return self.max_remote_record_ratio

    @property
    def active_remote_peers(self) -> int:
        """Compatibility/reporting value: the all-rank lower bound."""
        return self.min_active_remote_peers

    @property
    def zero_remote_peers(self) -> int:
        """Compatibility/reporting value: the all-rank upper bound."""
        return self.max_zero_remote_peers

    @classmethod
    def from_peer_record_counts(
        cls,
        *,
        num_nodes: int,
        tokens: int,
        local_node: int,
        peer_record_counts: Sequence[int],
        globally_agreed: bool = False,
    ) -> "LowLatencyDemandHint":
        """Build a one-rank diagnostic hint from exact destination counts.

        ``peer_record_counts`` has one entry per destination node, including
        ``local_node``.  Its remote portion counts unique physical records,
        not Top-K slots.  A one-rank object is intentionally not accepted as
        proof of a cross-rank compact protocol, even if ``globally_agreed`` is
        set; use :meth:`from_global_peer_record_counts` for that contract.
        """
        if num_nodes < 2 or tokens < 1 or not 0 <= local_node < num_nodes:
            raise ValueError("invalid topology or token count for demand hint")
        if len(peer_record_counts) != num_nodes:
            raise ValueError(
                "peer_record_counts must have one entry per node: "
                f"expected {num_nodes}, got {len(peer_record_counts)}"
            )
        remote = tuple(
            int(value) for node, value in enumerate(peer_record_counts)
            if node != local_node
        )
        load = LowLatencyPeerLoad.from_counts(remote, tokens)
        return cls._from_loads((load,), globally_agreed=False)

    @classmethod
    def from_global_peer_record_counts(
        cls,
        *,
        num_nodes: int,
        tokens: int,
        local_nodes: Sequence[int],
        peer_record_counts_by_rank: Sequence[Sequence[int]],
    ) -> "LowLatencyDemandHint":
        """Create the required all-rank envelope without a DeepEP D2H readback.

        The framework/router must already own these physical record counts, or
        have obtained them as part of its own routing collective.  Every row
        has one count per destination node; ``local_nodes[row]`` identifies
        the source node of that row.  All ranks should receive this same
        envelope object/values before selecting compact transport.
        """
        if len(local_nodes) != len(peer_record_counts_by_rank):
            raise ValueError("local_nodes and peer_record_counts_by_rank differ in length")
        if not peer_record_counts_by_rank:
            raise ValueError("at least one rank load is required")
        loads = []
        for local_node, counts in zip(local_nodes, peer_record_counts_by_rank):
            one_rank = cls.from_peer_record_counts(
                num_nodes=num_nodes,
                tokens=tokens,
                local_node=int(local_node),
                peer_record_counts=counts,
            )
            loads.extend(one_rank.peer_loads)
        return cls._from_loads(tuple(loads), globally_agreed=True)

    @classmethod
    def _from_loads(
        cls, loads: Tuple[LowLatencyPeerLoad, ...], globally_agreed: bool
    ) -> "LowLatencyDemandHint":
        if not loads:
            raise ValueError("at least one peer load is required")
        max_ratio = max(load.remote_record_ratio for load in loads)
        min_ratio = min(load.remote_record_ratio for load in loads)
        min_active = min(load.active_remote_peers for load in loads)
        max_active = max(load.active_remote_peers for load in loads)
        max_zero = max(load.zero_remote_peers for load in loads)
        max_skew = max(load.max_peer_to_mean for load in loads)
        min_nonzero_skew = min(load.min_nonzero_peer_to_mean for load in loads)
        if max_ratio >= 1.0:
            demand = LowLatencyDemandClass.BALANCED
        elif max_zero > 0:
            demand = LowLatencyDemandClass.SPARSE_SUBSET_PEERS
        else:
            demand = LowLatencyDemandClass.SPARSE_ALL_PEERS
        return cls(
            demand=demand,
            max_remote_record_ratio=max_ratio,
            min_remote_record_ratio=min_ratio,
            min_active_remote_peers=min_active,
            max_active_remote_peers=max_active,
            max_zero_remote_peers=max_zero,
            max_peer_to_mean=max_skew,
            min_nonzero_peer_to_mean=min_nonzero_skew,
            globally_agreed=globally_agreed,
            peer_loads=loads,
        )


RouteHint = Union[LowLatencyDemandHint, LowLatencyDemandClass, int, str, None]


@dataclass(frozen=True)
class LowLatencyRouteDecision:
    """Compatibility result; Buffer owns production routing."""
    mode: LowLatencyRouteMode
    reason: str
    rule_id: Optional[str] = None


def choose_low_latency_route(num_nodes: int, hidden: int, tokens: int,
                             demand_hint: RouteHint = None, *,
                             num_max_tokens: Optional[int] = None,
                             num_topk: int = 8) -> LowLatencyRouteDecision:
    """Deprecated hint selector retained for ci-release import compatibility."""
    return LowLatencyRouteDecision(
        LowLatencyRouteMode.LAYERED_OPT,
        "legacy hint selector retired; Buffer uses native hardware admission")


def select_low_latency_route(num_nodes: int, hidden: int, tokens: int,
                             demand_hint: RouteHint = None, *,
                             num_max_tokens: Optional[int] = None,
                             num_topk: int = 8) -> LowLatencyRouteMode:
    return choose_low_latency_route(
        num_nodes, hidden, tokens, demand_hint,
        num_max_tokens=num_max_tokens, num_topk=num_topk).mode
