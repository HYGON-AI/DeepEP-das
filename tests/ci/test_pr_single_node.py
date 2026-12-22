# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Pytest entry points for the DeepEP single-node HCU PR tests.

The upstream test_intranode.py / test_low_latency.py files are script-style
distributed programs: each spawns its own eight ranks. They are run unchanged
as one pytest test case per script so pytest can emit the standard JUnit XML
report used by CI.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]


def positive_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, str(default))
    try:
        value = int(raw)
    except ValueError:
        pytest.fail(f"{name} must be a positive integer, got {raw!r}")
    if value <= 0:
        pytest.fail(f"{name} must be a positive integer, got {raw!r}")
    return value


def run_single_node_test(test_name: str, master_port: int):
    source_dir = Path(os.environ.get("DEEPEP_SOURCE_DIR") or REPO_ROOT)
    log_dir = Path(os.environ.get("DEEPEP_TEST_LOG_DIR") or REPO_ROOT / "ci-logs")
    num_processes = positive_int_env("DEEPEP_PR_NUM_PROCESSES", 8)
    test_timeout = positive_int_env("DEEPEP_PR_TEST_TIMEOUT_SECONDS", 3600)

    import torch

    devices = torch.cuda.device_count()
    if devices < num_processes:
        pytest.fail(
            f"PR tests require {num_processes} HCU devices, but only {devices} are visible"
        )

    test_file = source_dir / "tests" / f"{test_name}.py"
    if not test_file.is_file():
        pytest.fail(f"Required PR test does not exist: {test_file}")

    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{test_name}.log"
    env = os.environ.copy()
    env.update(
        {
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(master_port),
            "RANK": "0",
            "WORLD_SIZE": "1",
        }
    )
    command = [
        "timeout",
        "--signal=TERM",
        "--kill-after=30s",
        str(test_timeout),
        sys.executable,
        "-u",
        str(test_file),
        "--num-processes",
        str(num_processes),
    ]

    print(f"Running tests/{test_name}.py with {num_processes} processes on one node", flush=True)
    with open(log_file, "w", encoding="utf-8") as handle:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            handle.write(line)
        returncode = process.wait()

    if returncode != 0:
        log_text = log_file.read_text(encoding="utf-8", errors="replace")
        tail = "\n".join(log_text.splitlines()[-80:])
        pytest.fail(
            f"tests/{test_name}.py exited with status {returncode}\n{tail}",
            pytrace=False,
        )


def test_intranode():
    run_single_node_test("test_intranode", 8361)


def test_low_latency():
    run_single_node_test("test_low_latency", 8362)
