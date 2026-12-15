# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Fail-closed A/B stability checks for fresh-MPI DeepEP performance logs."""

from __future__ import annotations

import argparse
import json
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


PERF_PREFIX = "DEEPEP_PERF_RESULT "
CORRECTNESS_PREFIX = "DEEPEP_CORRECTNESS "


@dataclass(frozen=True)
class RunResult:
    path: Path
    endpoint_us: float
    dispatch_us: float
    combine_us: float
    min_rank_bw_gbps: float
    correctness_ranks: int
    world_size: int
    payload: dict


def _positive(value: object, name: str) -> float:
    result = float(value)
    if result <= 0:
        raise ValueError(f"{name} must be positive, got {result}")
    return result


def parse_run_log(path: Path, expected_world_size: int = 32) -> RunResult:
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    payloads = []
    for line in lines:
        position = line.find(PERF_PREFIX)
        if position >= 0:
            payloads.append(json.loads(line[position + len(PERF_PREFIX):]))
    if len(payloads) != 1:
        raise ValueError(f"{path}: expected one {PERF_PREFIX.strip()} row, got {len(payloads)}")
    passed_ranks = {
        int(match.group(1))
        for match in re.finditer(
            r"DEEPEP_CORRECTNESS rank=(\d+) status=PASS", text)
    }
    payload = payloads[0]
    world_size = int(payload.get("world_size", -1))
    if world_size != expected_world_size:
        raise ValueError(f"{path}: world_size={world_size}, expected {expected_world_size}")
    if len(passed_ranks) != expected_world_size:
        raise ValueError(
            f"{path}: correctness ranks={len(passed_ranks)}, expected {expected_world_size}")
    return RunResult(
        path=path,
        endpoint_us=_positive(payload.get("endpoint_all_rank_max_us"), "endpoint"),
        dispatch_us=_positive(payload.get("dispatch_all_rank_max_us"), "dispatch"),
        combine_us=_positive(payload.get("combine_all_rank_max_us"), "combine"),
        min_rank_bw_gbps=_positive(
            payload.get("endpoint_min_rank_bw_gbps"), "min-rank bandwidth"),
        correctness_ranks=len(passed_ranks),
        world_size=world_size,
        payload=payload,
    )


def relative_span_pct(values: Iterable[float]) -> float:
    values = list(values)
    center = statistics.mean(values)
    return 0.0 if center == 0 else (max(values) - min(values)) / center * 100.0


def evaluate_aba(
    a_before: RunResult,
    candidates: list[RunResult],
    a_after: RunResult,
    *,
    max_anchor_drift_pct: float = 5.0,
    max_candidate_spread_pct: float = 5.0,
) -> dict:
    if not candidates:
        raise ValueError("at least one candidate run is required")
    signatures = {
        tuple(run.payload.get(key) for key in (
            "world_size", "tokens", "hidden", "experts", "topk", "pattern",
            "quant_type", "quant_group_size", "warmups", "tests"))
        for run in (a_before, *candidates, a_after)
    }
    reasons = []
    if len(signatures) != 1:
        reasons.append("shape_or_measurement_contract_mismatch")
    anchor_values = [a_before.endpoint_us, a_after.endpoint_us]
    candidate_values = [run.endpoint_us for run in candidates]
    anchor_drift = relative_span_pct(anchor_values)
    candidate_spread = relative_span_pct(candidate_values)
    if anchor_drift > max_anchor_drift_pct:
        reasons.append("baseline_cross_cluster_drift")
    if len(candidate_values) > 1 and candidate_spread > max_candidate_spread_pct:
        reasons.append("candidate_cross_cluster_drift")
    anchor_us = statistics.mean(anchor_values)
    candidate_us = statistics.median(candidate_values)
    return {
        "valid": not reasons,
        "reasons": reasons,
        "baseline_anchor_us": anchor_us,
        "candidate_median_us": candidate_us,
        "speedup_pct": (anchor_us - candidate_us) / anchor_us * 100.0,
        "baseline_anchor_drift_pct": anchor_drift,
        "candidate_spread_pct": candidate_spread,
        "baseline_runs": [str(a_before.path), str(a_after.path)],
        "candidate_runs": [str(run.path) for run in candidates],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a-before", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, action="append", required=True)
    parser.add_argument("--a-after", type=Path, required=True)
    parser.add_argument("--world-size", type=int, default=32)
    parser.add_argument("--max-anchor-drift-pct", type=float, default=5.0)
    parser.add_argument("--max-candidate-spread-pct", type=float, default=5.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate_aba(
        parse_run_log(args.a_before, args.world_size),
        [parse_run_log(path, args.world_size) for path in args.candidate],
        parse_run_log(args.a_after, args.world_size),
        max_anchor_drift_pct=args.max_anchor_drift_pct,
        max_candidate_spread_pct=args.max_candidate_spread_pct,
    )
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    if not result["valid"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
