#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""生成分层低延迟测试使用的确定性 Top-K 路由数据。"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import List

import torch


# 八种正式分布；peer_r38/peer_hot 只保留为兼容旧测试名称。
PATTERNS = (
    "peer_r100", "peer_r25", "peer_r38", "peer_r50", "peer_r75",
    "peer_r33", "peer_r67", "peer_hot", "peer_skew_25_75_75",
    "peer_skew_25_25_75",
)
DEFAULT_PATTERNS = (
    "peer_r100", "peer_r75", "peer_r67", "peer_r50", "peer_r33", "peer_r25",
    "peer_skew_25_75_75", "peer_skew_25_25_75",
)


@dataclass(frozen=True)
class LayeredPatternSpec:
    remote_record_ratio: float
    active_remote_peers: int
    remote_token_fraction: float
    # Canonical per-source fraction multiset.  For globally anchored skew
    # patterns, the concrete ordering is resolved from the source node.
    peer_token_fractions: tuple[float, ...] = ()
    global_hot_peers: int = 0

    @property
    def ratio(self) -> float:
        return self.remote_record_ratio

    def realized_remote_record_ratio(self, num_tokens: int, num_nodes: int) -> float:
        """Return the integer-record ratio produced for this token count."""
        if num_tokens < 1 or num_nodes < 2:
            raise ValueError("num_tokens and num_nodes must be positive")
        remote_peers = num_nodes - 1
        if self.peer_token_fractions:
            fractions = self.peer_token_fractions
        else:
            fractions = tuple(
                self.remote_token_fraction if index < self.active_remote_peers else 0.0
                for index in range(remote_peers))
        if len(fractions) != remote_peers:
            raise ValueError("peer fraction count does not match remote peers")
        records = sum(int(round(num_tokens * fraction)) for fraction in fractions)
        return records / (remote_peers * num_tokens)


def resolve_remote_peer_fractions(
    spec: LayeredPatternSpec, *, num_nodes: int, local_node: int,
) -> tuple[list[int], tuple[float, ...]]:
    """Resolve source-relative peers while keeping skew hotspots global."""
    if not 0 <= local_node < num_nodes:
        raise ValueError(f"invalid local_node={local_node} for num_nodes={num_nodes}")
    remote_nodes = [(local_node + offset) % num_nodes for offset in range(1, num_nodes)]
    if spec.global_hot_peers:
        preferred_hot_nodes = list(range(spec.global_hot_peers))
        hot_nodes = [node for node in preferred_hot_nodes if node != local_node]
        for node in remote_nodes:
            if len(hot_nodes) >= spec.global_hot_peers:
                break
            if node not in hot_nodes:
                hot_nodes.append(node)
        fractions = tuple(0.75 if node in hot_nodes else 0.25 for node in remote_nodes)
    elif spec.peer_token_fractions:
        fractions = spec.peer_token_fractions
    else:
        fractions = tuple(
            spec.remote_token_fraction if index < spec.active_remote_peers else 0.0
            for index in range(num_nodes - 1))
    if len(fractions) != len(remote_nodes):
        raise ValueError("peer fraction count does not match remote peers")
    return remote_nodes, fractions


def pattern_spec(pattern: str, num_nodes: int) -> LayeredPatternSpec:
    """返回指定模式的物理 ``(token, destination_node)`` record 形状。"""
    if num_nodes < 2:
        raise ValueError(f"layered tests require at least 2 nodes, got {num_nodes}")
    key = {
        "balanced": "peer_r100", "dense": "peer_r100", "hca_hot": "peer_r25",
        "node_hot": "peer_r33", "unbalanced": "peer_r33",
    }.get(pattern.strip().lower(), pattern.strip().lower())
    if key not in PATTERNS:
        raise ValueError(f"unsupported DEEPEP_TEST_PATTERN={pattern!r}; use {', '.join(PATTERNS)}")
    ratios = {
        "peer_r100": 1.0, "peer_r25": 0.25, "peer_r38": 0.375,
        "peer_r50": 0.50, "peer_r75": 0.75, "peer_r33": 1.0 / 3.0,
        "peer_r67": 2.0 / 3.0, "peer_hot": 0.5,
    }
    remote_peers = num_nodes - 1
    active = remote_peers
    if key == "peer_r33":
        active = 1
    elif key in ("peer_r67", "peer_hot"):
        active = min(2, remote_peers)
    if key == "peer_skew_25_75_75":
        if remote_peers != 3:
            raise ValueError(f"{key} requires exactly 4 nodes, got {num_nodes}")
        # Physical nodes 0 and 1 are globally preferred. If a source is one
        # of them, the first cold node is the deterministic fallback.
        return LayeredPatternSpec(
            7.0 / 12.0, 3, 1.0, (0.25, 0.75, 0.75), global_hot_peers=2)
    if key == "peer_skew_25_25_75":
        if remote_peers != 3:
            raise ValueError(f"{key} requires exactly 4 nodes, got {num_nodes}")
        # Physical node 0 is globally preferred; node 1 is its fallback for
        # traffic sourced by node 0.
        return LayeredPatternSpec(
            5.0 / 12.0, 3, 1.0, (0.25, 0.25, 0.75), global_hot_peers=1)
    ratio = ratios[key]
    if key == "peer_hot":
        # Peer 0 carries every token, peer 1 half, remaining peers none.
        # This is intentionally not an alias of peer_r33/peer_r67.
        fractions = (1.0, 0.5) + (0.0,) * max(0, remote_peers - 2)
        return LayeredPatternSpec(ratio, active, 1.0, fractions)
    return LayeredPatternSpec(ratio, active, min(1.0, ratio / (active / remote_peers)))


def summarize_layered_topk(
    topk: torch.Tensor, *, num_experts: int, num_nodes: int, local_node: int,
) -> dict[str, object]:
    """测量 Top-K 中实际编码的物理 record 分布。"""
    if topk.ndim != 2 or num_experts % num_nodes or not 0 <= local_node < num_nodes:
        raise ValueError("invalid topk, expert count, node count, or local node")
    experts_per_node = num_experts // num_nodes
    counts = []
    for node in range(num_nodes):
        if node != local_node:
            begin = node * experts_per_node
            counts.append(int(((topk >= begin) & (topk < begin + experts_per_node)).any(dim=1).sum().item()))
    ratio = sum(counts) / (len(counts) * int(topk.shape[0]))
    return {
        "remote_peer_record_counts": counts,
        "remote_record_ratio": ratio,
        "active_remote_peers": sum(count > 0 for count in counts),
        "zero_remote_peers": sum(count == 0 for count in counts),
    }


def build_global_peer_record_counts(
    *, num_tokens: int, num_ranks: int, pattern: str,
) -> tuple[list[int], list[list[int]]]:
    """Return the deterministic all-rank physical record envelope on CPU."""
    if num_ranks % 8:
        raise ValueError(f"expected 8 ranks per node, got {num_ranks}")
    num_nodes = num_ranks // 8
    spec = pattern_spec(pattern, num_nodes)
    local_nodes = []
    counts_by_rank = []
    for rank in range(num_ranks):
        local_node = rank // 8
        remote_nodes, fractions = resolve_remote_peer_fractions(
            spec, num_nodes=num_nodes, local_node=local_node)
        counts = [0] * num_nodes
        for node, fraction in zip(remote_nodes, fractions):
            counts[node] = int(round(num_tokens * fraction))
        local_nodes.append(local_node)
        counts_by_rank.append(counts)
    return local_nodes, counts_by_rank


def build_layered_topk(
    *, num_tokens: int, num_experts: int, num_topk: int, num_ranks: int,
    rank: int, pattern: str, device: torch.device, mask_count: int = 0, seed: int = 0,
) -> torch.Tensor:
    """构造可复现的专家 ID；每个模式都对应可验证的物理 record 比例。"""
    if num_ranks % 8:
        raise ValueError(f"expected 8 ranks per node, got {num_ranks}")
    num_nodes = num_ranks // 8
    if num_experts % num_nodes:
        raise ValueError(f"num_experts={num_experts} is not divisible by nodes={num_nodes}")
    experts_per_node = num_experts // num_nodes
    if num_topk > experts_per_node:
        raise ValueError("num_topk must fit in one node's expert span")
    spec = pattern_spec(pattern, num_nodes)
    if num_topk < spec.active_remote_peers:
        raise ValueError("num_topk must cover every active remote peer")
    local_node = rank // 8
    local_begin = local_node * experts_per_node
    remote_nodes, peer_fractions = resolve_remote_peer_fractions(
        spec, num_nodes=num_nodes, local_node=local_node)
    topk = torch.empty((num_tokens, num_topk), dtype=torch.int64, device=device)
    for token in range(num_tokens):
        values: List[int] = []
        for peer_index, node in enumerate(remote_nodes):
            if token < int(round(num_tokens * peer_fractions[peer_index])):
                values.append(node * experts_per_node + (token + rank + peer_index) % experts_per_node)
        local_slot = 0
        while len(values) < num_topk:
            candidate = local_begin + (token + rank + local_slot) % experts_per_node
            local_slot += 1
            if candidate not in values:
                values.append(candidate)
        topk[token] = torch.tensor(values[:num_topk], dtype=torch.int64, device=device)
    if mask_count:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed + rank)
        for _ in range(mask_count):
            token = int(torch.randint(num_tokens, (1,), generator=generator).item())
            slot = int(torch.randint(num_topk, (1,), generator=generator).item())
            topk[token, slot] = -1
    return topk


def build_audit(args: argparse.Namespace) -> dict[str, object]:
    num_nodes = args.num_ranks // 8
    if num_nodes != 4:
        raise ValueError("the canonical eight-shape audit requires EP32 / four nodes")
    patterns = []
    signatures = set()
    for pattern in args.patterns:
        spec = pattern_spec(pattern, num_nodes)
        ranks = []
        digest = hashlib.sha256()
        _, expected_counts_by_rank = build_global_peer_record_counts(
            num_tokens=args.num_tokens, num_ranks=args.num_ranks, pattern=pattern)
        global_remote_record_counts = [0] * num_nodes
        expected_ratio = spec.realized_remote_record_ratio(args.num_tokens, num_nodes)
        for rank in range(args.num_ranks):
            topk = build_layered_topk(num_tokens=args.num_tokens, num_experts=args.num_experts,
                num_topk=args.num_topk, num_ranks=args.num_ranks, rank=rank, pattern=pattern,
                device=torch.device("cpu"), seed=args.seed)
            digest.update(topk.numpy().tobytes())
            measured = summarize_layered_topk(topk, num_experts=args.num_experts,
                num_nodes=num_nodes, local_node=rank // 8)
            local_node = rank // 8
            expected_absolute = expected_counts_by_rank[rank]
            expected_remote = [
                count for node, count in enumerate(expected_absolute) if node != local_node]
            if measured["remote_peer_record_counts"] != expected_remote:
                raise AssertionError(
                    f"{pattern} rank={rank}: peer-vector mismatch "
                    f"measured={measured['remote_peer_record_counts']} expected={expected_remote}")
            if abs(float(measured["remote_record_ratio"]) - expected_ratio) > 1e-12:
                raise AssertionError(f"{pattern} rank={rank}: ratio mismatch {measured}")
            if measured["active_remote_peers"] != spec.active_remote_peers:
                raise AssertionError(f"{pattern} rank={rank}: peer-count mismatch {measured}")
            for node, count in enumerate(expected_absolute):
                global_remote_record_counts[node] += count
            ranks.append({"rank": rank, **measured})
        signature = digest.hexdigest()
        if signature in signatures:
            raise AssertionError(f"{pattern}: generated Top-K tensor duplicates another pattern")
        signatures.add(signature)
        if pattern.startswith("peer_skew_") and len(set(global_remote_record_counts)) == 1:
            raise AssertionError(
                f"{pattern}: expected a global physical-node hotspot, got "
                f"{global_remote_record_counts}")
        patterns.append({"pattern": pattern, "expected_remote_record_ratio": expected_ratio,
            "expected_active_remote_peers": spec.active_remote_peers,
            "remote_token_fraction": spec.remote_token_fraction,
            "global_remote_record_counts": global_remote_record_counts,
            "topk_sha256": signature, "ranks": ranks})
    return {"status": "PASS", "definition": "remote_record_ratio = unique (token,destination_node) records / ((num_nodes - 1) * num_tokens)",
        "num_ranks": args.num_ranks, "num_nodes": num_nodes, "num_tokens": args.num_tokens,
        "num_experts": args.num_experts, "num_topk": args.num_topk,
        "unique_topk_tensors": len(signatures), "patterns": patterns}


def main() -> None:
    parser = argparse.ArgumentParser(description="生成并校验分层低延迟测试的八种数据分布")
    parser.add_argument("--num-ranks", type=int, default=32)
    parser.add_argument("--num-tokens", type=int, default=128)
    parser.add_argument("--num-experts", type=int, default=256)
    parser.add_argument("--num-topk", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--patterns", nargs="+", default=DEFAULT_PATTERNS)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = json.dumps(build_audit(args), indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
