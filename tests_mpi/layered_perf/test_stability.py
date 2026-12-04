# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

import json
import tempfile
import unittest
from pathlib import Path

from tests_mpi.layered_perf.stability import evaluate_aba, parse_run_log


def write_log(root: Path, name: str, endpoint_us: float) -> Path:
    path = root / name
    payload = {
        "world_size": 32,
        "tokens": 128,
        "hidden": 6144,
        "experts": 384,
        "topk": 8,
        "pattern": "peer_r25",
        "quant_type": 1,
        "quant_group_size": 0,
        "warmups": 50,
        "tests": 50,
        "endpoint_all_rank_max_us": endpoint_us,
        "endpoint_min_rank_bw_gbps": 24.0,
        "dispatch_all_rank_max_us": 300.0,
        "combine_all_rank_max_us": 420.0,
    }
    lines = [f"DEEPEP_CORRECTNESS rank={rank} status=PASS" for rank in range(32)]
    lines.append("DEEPEP_PERF_RESULT " + json.dumps(payload))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class StabilityTest(unittest.TestCase):
    def test_accepts_one_cluster(self):
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            before = parse_run_log(write_log(root, "a1.log", 782.52))
            first = parse_run_log(write_log(root, "b1.log", 789.99))
            second = parse_run_log(write_log(root, "b2.log", 786.50))
            after = parse_run_log(write_log(root, "a2.log", 783.98))
            result = evaluate_aba(before, [first, second], after)
            self.assertTrue(result["valid"])
            self.assertLess(result["baseline_anchor_drift_pct"], 1.0)

    def test_rejects_cross_cluster_anchors(self):
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            before = parse_run_log(write_log(root, "fast.log", 561.0))
            candidate = parse_run_log(write_log(root, "candidate.log", 785.0))
            after = parse_run_log(write_log(root, "slow.log", 783.0))
            result = evaluate_aba(before, [candidate], after)
            self.assertFalse(result["valid"])
            self.assertIn("baseline_cross_cluster_drift", result["reasons"])


if __name__ == "__main__":
    unittest.main()
