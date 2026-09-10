# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Calibrated, fail-closed route selection for low-latency layered calls.

The selector deliberately consumes *routing statistics already owned by the
framework*.  Reading DeepEP's device plan back to the host merely to select a
route would serialize the low-latency operation and erase the intended gain.

This module is not a ``balanced``/``hot`` string switch.  Its input is a
group-wide envelope of exact physical ``(token, destination_node)`` record
counts.  A policy rule can constrain token/hidden shape, record ratio, active
and zero peer counts, and the remote-peer skew independently.  A missing or
non-global measurement always chooses ``LAYERED_OPT``.
"""

from dataclasses import dataclass
from enum import IntEnum
from math import ceil, isfinite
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
class LowLatencyRouteRule:
    """One ABBA-calibrated region in the selector dictionary."""

    rule_id: str
    nodes: int
    hidden: Optional[int]
    token_min: int
    token_max: int
    mode: LowLatencyRouteMode
    num_max_tokens: Optional[int] = None
    num_topk: Optional[int] = None
    min_remote_record_ratio: float = 0.0
    max_remote_record_ratio: float = 1.0
    min_active_remote_peers: int = 0
    max_active_remote_peers: Optional[int] = None
    max_zero_remote_peers: Optional[int] = None
    max_peer_to_mean: float = float("inf")
    min_nonzero_peer_to_mean: float = 0.0
    min_saved_remote_records: int = 0
    minimum_observed_gain_pct: float = 0.0

    def guaranteed_saved_remote_records(
        self, nodes: int, tokens: int, hint: LowLatencyDemandHint
    ) -> int:
        """Conservative record saving for this route and group envelope."""
        remote_peers = nodes - 1
        if self.mode == LowLatencyRouteMode.DEVELOP_COMPACT:
            dense = remote_peers * tokens
            # max_remote_record_ratio is the worst source rank.  Ceil keeps a
            # floating-point representation error from overstating savings.
            compact = ceil(dense * hint.max_remote_record_ratio - 1e-12)
            return max(0, dense - compact)
        if self.mode == LowLatencyRouteMode.DEVELOP_SPARSE_PEER:
            guaranteed_zero_peers = max(
                0, remote_peers - hint.max_active_remote_peers)
            return guaranteed_zero_peers * tokens
        return 0

    def matches(self, nodes: int, hidden: int, tokens: int,
                num_max_tokens: int, num_topk: int,
                hint: LowLatencyDemandHint) -> bool:
        return (
            self.nodes == nodes
            and (self.hidden is None or self.hidden == hidden)
            and self.token_min <= tokens <= self.token_max
            and (self.num_max_tokens is None or
                 self.num_max_tokens == num_max_tokens)
            and (self.num_topk is None or self.num_topk == num_topk)
            and self.min_remote_record_ratio <= hint.min_remote_record_ratio
            and hint.max_remote_record_ratio <= self.max_remote_record_ratio
            and hint.min_active_remote_peers >= self.min_active_remote_peers
            and (self.max_active_remote_peers is None or
                 hint.max_active_remote_peers <= self.max_active_remote_peers)
            and (self.max_zero_remote_peers is None or
                 hint.max_zero_remote_peers <= self.max_zero_remote_peers)
            and hint.max_peer_to_mean <= self.max_peer_to_mean
            and hint.min_nonzero_peer_to_mean >= self.min_nonzero_peer_to_mean
            and self.guaranteed_saved_remote_records(nodes, tokens, hint)
            >= self.min_saved_remote_records
        )


@dataclass(frozen=True)
class LowLatencyRouteDecision:
    """Inspectable result so a framework can log why a route was selected."""

    mode: LowLatencyRouteMode
    reason: str
    rule_id: Optional[str] = None


# These test aliases are deliberately kept out of the production contract.
# They create synthetic *global* envelopes solely for the MPI harness.
_TEST_ALIAS_LOADS = {
    "balanced": (LowLatencyDemandClass.BALANCED, 1.0, 3, 0, 1.0, 1.0),
    "dense": (LowLatencyDemandClass.BALANCED, 1.0, 3, 0, 1.0, 1.0),
    "hca_hot": (LowLatencyDemandClass.SPARSE_ALL_PEERS, 0.25, 3, 0, 1.0, 1.0),
    "peer_r25": (LowLatencyDemandClass.SPARSE_ALL_PEERS, 0.25, 3, 0, 1.0, 1.0),
    "peer_r38": (LowLatencyDemandClass.SPARSE_ALL_PEERS, 0.375, 3, 0, 1.0, 1.0),
    "peer_r50": (LowLatencyDemandClass.SPARSE_ALL_PEERS, 0.50, 3, 0, 1.0, 1.0),
    "peer_r62": (LowLatencyDemandClass.SPARSE_ALL_PEERS, 0.625, 3, 0, 1.0, 1.0),
    "peer_r75": (LowLatencyDemandClass.SPARSE_ALL_PEERS, 0.75, 3, 0, 1.0, 1.0),
    "peer_r88": (LowLatencyDemandClass.SPARSE_ALL_PEERS, 0.875, 3, 0, 1.0, 1.0),
    "sparse_all_peers": (LowLatencyDemandClass.SPARSE_ALL_PEERS, 0.25, 3, 0, 1.0, 1.0),
    "node_hot": (LowLatencyDemandClass.SPARSE_SUBSET_PEERS, 1.0 / 3.0, 1, 2, 1.0, 1.0),
    "peer_r33": (LowLatencyDemandClass.SPARSE_SUBSET_PEERS, 1.0 / 3.0, 1, 2, 1.0, 1.0),
    "peer_r67": (LowLatencyDemandClass.SPARSE_SUBSET_PEERS, 2.0 / 3.0, 2, 1, 1.0, 1.0),
    "sparse_subset_peers": (LowLatencyDemandClass.SPARSE_SUBSET_PEERS, 1.0 / 3.0, 1, 2, 1.0, 1.0),
}


def _test_alias_hint(name: str) -> Optional[LowLatencyDemandHint]:
    key = name.strip().lower()
    if key in ("", "auto", "legacy", "none"):
        return None
    try:
        demand, ratio, active, zero, max_skew, min_skew = _TEST_ALIAS_LOADS[key]
    except KeyError as exc:
        choices = ", ".join(sorted(_TEST_ALIAS_LOADS))
        raise ValueError(
            f"Unknown low-latency demand hint {name!r}; use one of: {choices}"
        ) from exc
    return LowLatencyDemandHint(
        demand=demand,
        max_remote_record_ratio=ratio,
        min_remote_record_ratio=ratio,
        min_active_remote_peers=active,
        max_active_remote_peers=active,
        max_zero_remote_peers=zero,
        max_peer_to_mean=max_skew,
        min_nonzero_peer_to_mean=min_skew,
        globally_agreed=True,
    )


def normalize_low_latency_demand_hint(hint: RouteHint) -> Optional[LowLatencyDemandHint]:
    """Normalize only; never inspect/synchronize a GPU tensor."""
    if hint is None:
        return None
    if isinstance(hint, LowLatencyDemandHint):
        return hint
    if isinstance(hint, str):
        return _test_alias_hint(hint)
    try:
        demand = LowLatencyDemandClass(hint)
    except ValueError as exc:
        raise ValueError(f"Invalid low-latency demand hint: {hint!r}") from exc
    # A coarse class contains neither peer shape nor all-rank agreement.
    return LowLatencyDemandHint(
        demand=demand,
        max_remote_record_ratio=1.0,
        min_remote_record_ratio=1.0,
        min_active_remote_peers=0,
        max_active_remote_peers=0,
        max_zero_remote_peers=0,
        max_peer_to_mean=float("inf"),
        min_nonzero_peer_to_mean=0.0,
        globally_agreed=False,
    )


# Calibrated values belong in data, not in pattern-name branches.  These
# regions come from the 2026-08-03 2N/4N full matrix plus five fresh matched
# groups at every boundary.  A boundary is admitted when at least four of the
# five groups are faster and the median delta is negative.  Dispatch-only and the
# generic Develop dense path are never production choices.
#
# The sparse-peer strategy has no compact pack/plan cost: its saving grows
# monotonically with the number of complete peer payloads skipped.  Its rules
# therefore use a hidden-specific minimum saved-record threshold.  Compact has
# compact pack/unpack cost as well, so its ratio and peer-uniformity gates stay
# explicit; saved-record count alone is intentionally insufficient.
LOW_LATENCY_ROUTE_POLICY_VERSION = "gfx936-shca-20260804-v6-merged-ci-release"
LOW_LATENCY_ROUTE_RULES: Tuple[LowLatencyRouteRule, ...] = (
    # Zero-demand peer admission.  Thresholds are exactly the first stable
    # five-group boundary for each hidden size: 64/48/32 skipped dense records.
    LowLatencyRouteRule(
        rule_id="4n-h4096-m128-zero-peer-save64",
        nodes=4, hidden=4096, token_min=1, token_max=128,
        mode=LowLatencyRouteMode.DEVELOP_SPARSE_PEER,
        num_max_tokens=128, num_topk=8,
        min_active_remote_peers=1, max_active_remote_peers=2,
        max_zero_remote_peers=2, min_saved_remote_records=64,
        minimum_observed_gain_pct=6.79,
    ),
    LowLatencyRouteRule(
        rule_id="4n-h6144-m128-zero-peer-save48",
        nodes=4, hidden=6144, token_min=1, token_max=128,
        mode=LowLatencyRouteMode.DEVELOP_SPARSE_PEER,
        num_max_tokens=128, num_topk=8,
        min_active_remote_peers=1, max_active_remote_peers=2,
        max_zero_remote_peers=2, min_saved_remote_records=48,
        minimum_observed_gain_pct=7.44,
    ),
    LowLatencyRouteRule(
        rule_id="4n-h7168-m128-zero-peer-save32",
        nodes=4, hidden=7168, token_min=1, token_max=128,
        mode=LowLatencyRouteMode.DEVELOP_SPARSE_PEER,
        num_max_tokens=128, num_topk=8,
        min_active_remote_peers=1, max_active_remote_peers=2,
        max_zero_remote_peers=2, min_saved_remote_records=32,
        minimum_observed_gain_pct=7.49,
    ),
    # All-peer compact admission.  Every rule requires uniform peer load;
    # skewed loads fail closed until they receive their own repeated profile.
    LowLatencyRouteRule(
        rule_id="4n-h4096-m128-r25-r38-save90-compact",
        # The latest ci-release merge makes token=48 a negative point; keep
        # Use compact only where the larger message amortizes the plan.
        nodes=4, hidden=4096, token_min=64, token_max=128,
        mode=LowLatencyRouteMode.DEVELOP_COMPACT,
        num_max_tokens=128, num_topk=8,
        min_remote_record_ratio=0.24, max_remote_record_ratio=0.385,
        min_active_remote_peers=3, max_active_remote_peers=3,
        max_zero_remote_peers=0, max_peer_to_mean=1.10,
        min_nonzero_peer_to_mean=0.90, min_saved_remote_records=90,
        minimum_observed_gain_pct=8.59,
    ),
    LowLatencyRouteRule(
        rule_id="4n-h6144-m128-r25-r38-save54-compact",
        nodes=4, hidden=6144, token_min=24, token_max=128,
        mode=LowLatencyRouteMode.DEVELOP_COMPACT,
        num_max_tokens=128, num_topk=8,
        min_remote_record_ratio=0.24, max_remote_record_ratio=0.385,
        min_active_remote_peers=3, max_active_remote_peers=3,
        max_zero_remote_peers=0, max_peer_to_mean=1.10,
        min_nonzero_peer_to_mean=0.90, min_saved_remote_records=54,
        minimum_observed_gain_pct=8.78,
    ),
    LowLatencyRouteRule(
        rule_id="4n-h6144-m128-r50-t64plus-compact",
        nodes=4, hidden=6144, token_min=64, token_max=128,
        mode=LowLatencyRouteMode.DEVELOP_COMPACT,
        num_max_tokens=128, num_topk=8,
        min_remote_record_ratio=0.49, max_remote_record_ratio=0.51,
        min_active_remote_peers=3, max_active_remote_peers=3,
        max_zero_remote_peers=0, max_peer_to_mean=1.10,
        min_nonzero_peer_to_mean=0.90, min_saved_remote_records=96,
        minimum_observed_gain_pct=1.29,
    ),
    LowLatencyRouteRule(
        rule_id="4n-h6144-m128-r75-t64-only-compact",
        nodes=4, hidden=6144, token_min=64, token_max=64,
        mode=LowLatencyRouteMode.DEVELOP_COMPACT,
        num_max_tokens=128, num_topk=8,
        min_remote_record_ratio=0.74, max_remote_record_ratio=0.76,
        min_active_remote_peers=3, max_active_remote_peers=3,
        max_zero_remote_peers=0, max_peer_to_mean=1.10,
        min_nonzero_peer_to_mean=0.90, min_saved_remote_records=48,
        minimum_observed_gain_pct=3.75,
    ),
    LowLatencyRouteRule(
        rule_id="4n-h7168-m128-r25-save36-compact",
        nodes=4, hidden=7168, token_min=16, token_max=128,
        mode=LowLatencyRouteMode.DEVELOP_COMPACT,
        num_max_tokens=128, num_topk=8,
        min_remote_record_ratio=0.24, max_remote_record_ratio=0.26,
        min_active_remote_peers=3, max_active_remote_peers=3,
        max_zero_remote_peers=0, max_peer_to_mean=1.10,
        min_nonzero_peer_to_mean=0.90, min_saved_remote_records=36,
        minimum_observed_gain_pct=2.28,
    ),
    LowLatencyRouteRule(
        rule_id="4n-h7168-m128-r38-save45-compact",
        nodes=4, hidden=7168, token_min=24, token_max=128,
        mode=LowLatencyRouteMode.DEVELOP_COMPACT,
        num_max_tokens=128, num_topk=8,
        min_remote_record_ratio=0.365, max_remote_record_ratio=0.385,
        min_active_remote_peers=3, max_active_remote_peers=3,
        max_zero_remote_peers=0, max_peer_to_mean=1.10,
        min_nonzero_peer_to_mean=0.90, min_saved_remote_records=45,
        minimum_observed_gain_pct=6.16,
    ),
    LowLatencyRouteRule(
        rule_id="4n-h7168-m128-r50-t32-only-compact",
        nodes=4, hidden=7168, token_min=32, token_max=32,
        mode=LowLatencyRouteMode.DEVELOP_COMPACT,
        num_max_tokens=128, num_topk=8,
        min_remote_record_ratio=0.49, max_remote_record_ratio=0.51,
        min_active_remote_peers=3, max_active_remote_peers=3,
        max_zero_remote_peers=0, max_peer_to_mean=1.10,
        min_nonzero_peer_to_mean=0.90, min_saved_remote_records=48,
        minimum_observed_gain_pct=9.54,
    ),
)


def choose_low_latency_route(num_nodes: int, hidden: int, tokens: int,
                             demand_hint: RouteHint = None, *,
                             num_max_tokens: Optional[int] = None,
                             num_topk: int = 8) -> LowLatencyRouteDecision:
    """Choose a route from the multi-dimensional calibrated dictionary."""
    if num_max_tokens is None:
        # Backward-compatible public calls describe a tight-capacity buffer.
        # Buffer.low_latency_dispatch always passes the real capacity.
        num_max_tokens = tokens
    if num_nodes <= 1 or tokens < 1:
        return LowLatencyRouteDecision(
            LowLatencyRouteMode.LAYERED_OPT,
            "not an internode compact admission")
    if num_max_tokens < tokens or num_topk < 1:
        return LowLatencyRouteDecision(
            LowLatencyRouteMode.LAYERED_OPT,
            "invalid token capacity or top-k: fail closed to layered_opt")
    hint = normalize_low_latency_demand_hint(demand_hint)
    if hint is None:
        return LowLatencyRouteDecision(
            LowLatencyRouteMode.LAYERED_OPT,
            "no route hint: fail closed to layered_opt")
    if not hint.globally_agreed:
        return LowLatencyRouteDecision(
            LowLatencyRouteMode.LAYERED_OPT,
            "peer-load hint is not a globally agreed envelope")
    if not isfinite(hint.max_peer_to_mean):
        return LowLatencyRouteDecision(
            LowLatencyRouteMode.LAYERED_OPT,
            "all-zero or invalid remote peer load")
    for rule in LOW_LATENCY_ROUTE_RULES:
        if rule.matches(num_nodes, hidden, tokens, num_max_tokens, num_topk, hint):
            return LowLatencyRouteDecision(
                rule.mode, "matched calibrated peer-load region", rule.rule_id)
    return LowLatencyRouteDecision(
        LowLatencyRouteMode.LAYERED_OPT,
        "no calibrated peer-load region matched")


def select_low_latency_route(num_nodes: int, hidden: int, tokens: int,
                             demand_hint: RouteHint = None, *,
                             num_max_tokens: Optional[int] = None,
                             num_topk: int = 8) -> LowLatencyRouteMode:
    """Compatibility wrapper returning only the selected backend mode."""
    return choose_low_latency_route(
        num_nodes, hidden, tokens, demand_hint,
        num_max_tokens=num_max_tokens, num_topk=num_topk,
    ).mode
