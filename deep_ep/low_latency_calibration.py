# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""One-time hardware calibration for the continuous low-latency cost model."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import hashlib
import json
import os
import fcntl
from pathlib import Path
import socket
import statistics
import tempfile
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist


CALIBRATION_SCHEMA_VERSION = 3
CALIBRATION_FILE_NAME = "hardware_calibration.json"


@dataclass(frozen=True)
class LowLatencyCalibration:
    valid: bool = False
    plan_launch_us: float = 0.0
    pack_gbps: float = 0.0
    scatter_gbps: float = 0.0
    rdma_fixed_us: float = 0.0
    rdma_gbps: float = 0.0
    notify_us: float = 0.0
    uncertainty_us: float = 0.0
    shadow_data_plane_valid: bool = False
    shadow_notify_us: float = 0.0
    shadow_transfer_fixed_us: float = 0.0
    shadow_transfer_gbps: float = 0.0
    shadow_uncertainty_us: float = 0.0
    shadow_small_us: float = 0.0
    shadow_large_us: float = 0.0
    source: str = "invalid"



def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _hca_fingerprint() -> List[Dict[str, str]]:
    names = tuple(filter(None, os.getenv(
        "ROCSHMEM_ALLOWED_IBV_DEVICES", "").split(",")))
    values = []
    for name in names:
        root = Path("/sys/class/infiniband") / name
        try:
            bdf = (root / "device").resolve().name
        except OSError:
            bdf = ""
        values.append({
            "name": name,
            "bdf": bdf,
            "state": _read_text(root / "ports/1/state"),
            "link_layer": _read_text(root / "ports/1/link_layer"),
            "firmware": _read_text(root / "fw_ver"),
        })
    return values


def _fingerprint(group_size: int) -> Dict[str, object]:
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    topo_path = Path(os.getenv("ROCSHMEM_TOPO_FILE_FORCE", ""))
    machine_id = _read_text(Path("/etc/machine-id")) or socket.gethostname()
    # These values describe hardware and transport capability, not one DeepEP
    # binary. Binding them to the extension hash made A/B binary switches
    # overwrite the same host cache and force a fresh, noisy measurement on
    # every switch. Schema changes invalidate stale measurement semantics.
    return {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "machine_id": machine_id,
        "hostname": socket.gethostname(),
        "torch_hip": str(getattr(torch.version, "hip", "")),
        "device_name": props.name,
        "device_count": torch.cuda.device_count(),
        "cu_count": props.multi_processor_count,
        "group_size": group_size,
        "topology_sha256": (
            _sha256_file(topo_path) if topo_path.is_file() else ""),
        "xdp": {
            "size": _read_text(Path("/sys/module/hycu/parameters/xdp_size")),
            "disable_xdp": os.getenv("ROCSHMEM_GDR_DISABLE_XDP", ""),
            "disable_hdp": os.getenv("ROCSHMEM_GDR_DISABLE_HDP", ""),
        },
        "hcas": _hca_fingerprint(),
    }


def _calibration_root() -> Path:
    configured = os.getenv("DEEPEP_CALIBRATION_DIR", "auto").strip()
    package_dir = Path(__file__).resolve().parent
    candidates = []
    if configured and configured.lower() != "auto":
        candidates.append(Path(configured))
    candidates.append(package_dir / ".calibration")
    candidates.append(Path(os.getenv(
        "XDG_CACHE_HOME", Path.home() / ".cache")) / "deepep")
    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / ".write_probe"
            probe.touch(exist_ok=True)
            probe.unlink(missing_ok=True)
            return candidate
        except OSError:
            continue
    raise OSError("no writable DeepEP calibration directory")


def _calibration_path(fingerprint: Dict[str, object]) -> Path:
    # Container images may carry the same /etc/machine-id on every node while
    # the package directory itself lives on a shared filesystem. Include the
    # host and device identity in the directory key so node-local calibration
    # files cannot invalidate or overwrite one another.
    machine_identity = {
        "machine_id": fingerprint["machine_id"],
        "hostname": fingerprint["hostname"],
        "device_name": fingerprint["device_name"],
        "device_count": fingerprint["device_count"],
    }
    machine_key = hashlib.sha256(
        json.dumps(
            machine_identity, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()[:16]
    root = _calibration_root() / machine_key
    root.mkdir(parents=True, exist_ok=True)
    return root / CALIBRATION_FILE_NAME


def _load_cached(path: Path, fingerprint: Dict[str, object]) -> Optional[LowLatencyCalibration]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        if document.get("schema_version") not in (2, CALIBRATION_SCHEMA_VERSION):
            return None
        cached_fingerprint = document.get("fingerprint")
        if document.get("schema_version") == 2 and isinstance(
                cached_fingerprint, dict):
            cached_fingerprint = dict(cached_fingerprint)
            cached_fingerprint["schema_version"] = CALIBRATION_SCHEMA_VERSION
        if cached_fingerprint != fingerprint:
            return None
        values = document.get("calibration", {})
        calibration = LowLatencyCalibration(**values, source="cache")
        return calibration if calibration.valid else None
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def _atomic_write(path: Path, fingerprint: Dict[str, object], calibration: LowLatencyCalibration) -> None:
    document = {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "fingerprint": fingerprint,
        "calibration": {
            key: value for key, value in asdict(calibration).items()
            if key != "source"
        },
    }
    encoded = (json.dumps(document, indent=2, sort_keys=True) + "\n").encode("utf-8")
    lock_path = path.with_suffix(path.suffix + ".lock")
    with lock_path.open("a+b") as lock_stream:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
        descriptor, temporary = tempfile.mkstemp(
            prefix=path.name + ".", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)


def _event_samples(operation: Callable[[], None], warmup: int = 3,
                   repeats: int = 9) -> Tuple[float, Tuple[float, ...]]:
    for _ in range(warmup):
        operation()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        operation()
        end.record()
        end.synchronize()
        samples.append(float(begin.elapsed_time(end)) * 1000.0)
    return statistics.median(samples), tuple(samples)


def _measure_local() -> Tuple[float, float, float, float]:
    device = torch.device("cuda", torch.cuda.current_device())
    launch_tensor = torch.ones(1, device=device)
    launch_us, launch_samples = _event_samples(
        lambda: launch_tensor.add_(0.0), repeats=13)

    byte_count = 4 * 1024 * 1024
    source = torch.empty(byte_count, dtype=torch.uint8, device=device)
    destination = torch.empty_like(source)
    pack_us, _ = _event_samples(lambda: destination.copy_(source))
    pack_gbps = byte_count / max(pack_us, 1e-6) / 1000.0

    rows, columns = 4096, 256
    scatter_source = torch.empty((rows, columns), dtype=torch.float32, device=device)
    scatter_destination = torch.empty_like(scatter_source)
    indices = torch.arange(rows - 1, -1, -1, device=device)
    scatter_us, _ = _event_samples(
        lambda: scatter_destination.index_copy_(0, indices, scatter_source))
    scatter_bytes = scatter_source.numel() * scatter_source.element_size()
    scatter_gbps = scatter_bytes / max(scatter_us, 1e-6) / 1000.0

    uncertainty_us = max(2.0, statistics.median(
        abs(value - launch_us) for value in launch_samples))
    return launch_us, pack_gbps, scatter_gbps, uncertainty_us


def _measure_fabric(group: dist.ProcessGroup) -> Tuple[float, float, float]:
    device = torch.device("cuda", torch.cuda.current_device())
    small = torch.ones(1, dtype=torch.float32, device=device)
    large = torch.ones(1024 * 1024, dtype=torch.float32, device=device)
    dist.barrier(group=group)
    fixed_us, _ = _event_samples(lambda: dist.all_reduce(small, group=group), repeats=7)
    large_us, large_samples = _event_samples(
        lambda: dist.all_reduce(large, group=group), repeats=7)
    payload_bytes = large.numel() * large.element_size()
    rdma_gbps = payload_bytes / max(large_us - fixed_us, 1.0) / 1000.0
    fabric_uncertainty = statistics.median(
        abs(value - large_us) for value in large_samples)
    return fixed_us, rdma_gbps, fabric_uncertainty


def _global_conservative(group: dist.ProcessGroup,
                         values: Sequence[float], op: dist.ReduceOp) -> Tuple[float, ...]:
    tensor = torch.tensor(values, dtype=torch.float32, device="cuda")
    dist.all_reduce(tensor, op=op, group=group)
    return tuple(float(value) for value in tensor.cpu().tolist())


def _globalize_cached_calibration(
        group: dist.ProcessGroup,
        calibration: LowLatencyCalibration) -> LowLatencyCalibration:
    """Make node-local cache values identical and fail-safe for admission."""
    plan_launch_us, rdma_fixed_us, notify_us, uncertainty_us = \
        _global_conservative(
            group,
            (calibration.plan_launch_us, calibration.rdma_fixed_us,
             calibration.notify_us, calibration.uncertainty_us),
            dist.ReduceOp.MAX,
        )
    pack_gbps, scatter_gbps, rdma_gbps = _global_conservative(
        group,
        (calibration.pack_gbps, calibration.scatter_gbps,
         calibration.rdma_gbps),
        dist.ReduceOp.MIN,
    )
    (shadow_notify_us, shadow_transfer_fixed_us, shadow_uncertainty_us,
     shadow_small_us, shadow_large_us) = _global_conservative(
            group,
            (calibration.shadow_notify_us,
             calibration.shadow_transfer_fixed_us,
             calibration.shadow_uncertainty_us,
             calibration.shadow_small_us,
             calibration.shadow_large_us),
            dist.ReduceOp.MAX,
        )
    shadow_valid_value, shadow_transfer_gbps = _global_conservative(
        group,
        (1.0 if calibration.shadow_data_plane_valid else 0.0,
         calibration.shadow_transfer_gbps),
        dist.ReduceOp.MIN,
    )
    values = (
        plan_launch_us, pack_gbps, scatter_gbps, rdma_fixed_us,
        rdma_gbps, notify_us, uncertainty_us,
    )
    return LowLatencyCalibration(
        valid=calibration.valid and all(value > 0.0 for value in values),
        plan_launch_us=plan_launch_us,
        pack_gbps=pack_gbps,
        scatter_gbps=scatter_gbps,
        rdma_fixed_us=rdma_fixed_us,
        rdma_gbps=rdma_gbps,
        notify_us=notify_us,
        uncertainty_us=uncertainty_us,
        shadow_data_plane_valid=(
            shadow_valid_value > 0.0 and shadow_transfer_gbps > 0.0),
        shadow_notify_us=shadow_notify_us,
        shadow_transfer_fixed_us=shadow_transfer_fixed_us,
        shadow_transfer_gbps=shadow_transfer_gbps,
        shadow_uncertainty_us=shadow_uncertainty_us,
        shadow_small_us=shadow_small_us,
        shadow_large_us=shadow_large_us,
        source="cache-global",
    )


def _measure_shadow_data_plane(group: dist.ProcessGroup, runtime):
    shadow_values = (False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if runtime is not None:
        try:
            shadow_values = tuple(runtime.measure_low_latency_data_plane())
        except Exception:
            pass
    (shadow_valid, shadow_notify_us, shadow_transfer_fixed_us,
     shadow_transfer_gbps, shadow_uncertainty_us, shadow_small_us,
     shadow_large_us) = shadow_values
    (shadow_notify_us, shadow_transfer_fixed_us, shadow_uncertainty_us,
     shadow_small_us, shadow_large_us) = _global_conservative(
            group,
            (shadow_notify_us, shadow_transfer_fixed_us,
             shadow_uncertainty_us, shadow_small_us, shadow_large_us),
            dist.ReduceOp.MAX,
        )
    shadow_valid_value, shadow_transfer_gbps = _global_conservative(
        group,
        (1.0 if shadow_valid else 0.0, shadow_transfer_gbps),
        dist.ReduceOp.MIN,
    )
    return (
        shadow_valid_value > 0.0 and shadow_transfer_gbps > 0.0,
        shadow_notify_us,
        shadow_transfer_fixed_us,
        shadow_transfer_gbps,
        shadow_uncertainty_us,
        shadow_small_us,
        shadow_large_us,
    )


def _measure(group: dist.ProcessGroup, runtime=None) -> LowLatencyCalibration:
    launch_us, pack_gbps, scatter_gbps, local_uncertainty = _measure_local()
    rdma_fixed_us, rdma_gbps, fabric_uncertainty = _measure_fabric(group)
    launch_us, rdma_fixed_us, uncertainty_us = _global_conservative(
        group,
        (launch_us, rdma_fixed_us,
         max(local_uncertainty, fabric_uncertainty)),
        dist.ReduceOp.MAX,
    )
    pack_gbps, scatter_gbps, rdma_gbps = _global_conservative(
        group, (pack_gbps, scatter_gbps, rdma_gbps), dist.ReduceOp.MIN)
    (shadow_valid, shadow_notify_us, shadow_transfer_fixed_us,
     shadow_transfer_gbps, shadow_uncertainty_us, shadow_small_us,
     shadow_large_us) = _measure_shadow_data_plane(group, runtime)
    return LowLatencyCalibration(
        valid=all(value > 0.0 for value in (
            launch_us, pack_gbps, scatter_gbps, rdma_fixed_us, rdma_gbps)),
        plan_launch_us=launch_us,
        pack_gbps=pack_gbps,
        scatter_gbps=scatter_gbps,
        rdma_fixed_us=rdma_fixed_us,
        rdma_gbps=rdma_gbps,
        notify_us=rdma_fixed_us,
        uncertainty_us=max(2.0, uncertainty_us),
        shadow_data_plane_valid=(
            shadow_valid and shadow_transfer_gbps > 0.0),
        shadow_notify_us=shadow_notify_us,
        shadow_transfer_fixed_us=shadow_transfer_fixed_us,
        shadow_transfer_gbps=shadow_transfer_gbps,
        shadow_uncertainty_us=shadow_uncertainty_us,
        shadow_small_us=shadow_small_us,
        shadow_large_us=shadow_large_us,
        source="measured",
    )


def _publish_environment(calibration: LowLatencyCalibration) -> None:
    os.environ["DEEPEP_CALIBRATION_VALID"] = "1" if calibration.valid else "0"
    os.environ["DEEPEP_CALIBRATION_SOURCE"] = calibration.source
    os.environ["DEEPEP_CALIBRATION_PLAN_LAUNCH_US"] = str(calibration.plan_launch_us)
    os.environ["DEEPEP_CALIBRATION_PACK_GBPS"] = str(calibration.pack_gbps)
    os.environ["DEEPEP_CALIBRATION_SCATTER_GBPS"] = str(calibration.scatter_gbps)
    os.environ["DEEPEP_CALIBRATION_RDMA_FIXED_US"] = str(calibration.rdma_fixed_us)
    os.environ["DEEPEP_CALIBRATION_RDMA_GBPS"] = str(calibration.rdma_gbps)
    os.environ["DEEPEP_CALIBRATION_NOTIFY_US"] = str(calibration.notify_us)
    os.environ["DEEPEP_CALIBRATION_UNCERTAINTY_US"] = str(calibration.uncertainty_us)
    os.environ["DEEPEP_CALIBRATION_SHADOW_VALID"] = (
        "1" if calibration.shadow_data_plane_valid else "0")
    os.environ["DEEPEP_CALIBRATION_SHADOW_NOTIFY_US"] = str(
        calibration.shadow_notify_us)
    os.environ["DEEPEP_CALIBRATION_SHADOW_TRANSFER_FIXED_US"] = str(
        calibration.shadow_transfer_fixed_us)
    os.environ["DEEPEP_CALIBRATION_SHADOW_TRANSFER_GBPS"] = str(
        calibration.shadow_transfer_gbps)
    os.environ["DEEPEP_CALIBRATION_SHADOW_UNCERTAINTY_US"] = str(
        calibration.shadow_uncertainty_us)


@lru_cache(maxsize=None)
def _disabled_calibration() -> LowLatencyCalibration:
    return LowLatencyCalibration()


_PROCESS_CALIBRATION: Optional[LowLatencyCalibration] = None


def initialize_low_latency_calibration(
        group: dist.ProcessGroup, runtime=None) -> LowLatencyCalibration:
    global _PROCESS_CALIBRATION
    if _PROCESS_CALIBRATION is not None:
        _publish_environment(_PROCESS_CALIBRATION)
        return _PROCESS_CALIBRATION
    if os.getenv("DEEPEP_CALIBRATION_DISABLE", "0") not in ("", "0"):
        calibration = _disabled_calibration()
        _publish_environment(calibration)
        _PROCESS_CALIBRATION = calibration
        return calibration
    fingerprint: Optional[Dict[str, object]] = None
    path: Optional[Path] = None
    cached: Optional[LowLatencyCalibration] = None
    try:
        fingerprint = _fingerprint(group.size())
        path = _calibration_path(fingerprint)
        force = os.getenv("DEEPEP_CALIBRATION_FORCE", "0") not in ("", "0")
        cached = None if force else _load_cached(path, fingerprint)
    except Exception:
        cached = None
    try:
        local_valid = torch.tensor(
            [1 if cached is not None else 0], dtype=torch.int32, device="cuda")
        dist.all_reduce(local_valid, op=dist.ReduceOp.MIN, group=group)
        if int(local_valid.item()) == 1:
            assert cached is not None
            calibration = _globalize_cached_calibration(group, cached)
            if runtime is not None and not calibration.shadow_data_plane_valid:
                shadow = _measure_shadow_data_plane(group, runtime)
                calibration = replace(
                    calibration,
                    shadow_data_plane_valid=shadow[0],
                    shadow_notify_us=shadow[1],
                    shadow_transfer_fixed_us=shadow[2],
                    shadow_transfer_gbps=shadow[3],
                    shadow_uncertainty_us=shadow[4],
                    shadow_small_us=shadow[5],
                    shadow_large_us=shadow[6],
                    source="cache-global-shadow",
                )
            local_rank = group.rank() % max(torch.cuda.device_count(), 1)
            if (local_rank == 0 and calibration.valid and path is not None and
                    fingerprint is not None):
                _atomic_write(path, fingerprint, calibration)
        else:
            calibration = _measure(group, runtime)
            local_rank = group.rank() % max(torch.cuda.device_count(), 1)
            if (local_rank == 0 and calibration.valid and path is not None and
                    fingerprint is not None):
                _atomic_write(path, fingerprint, calibration)
        assert calibration is not None
    except Exception:
        calibration = LowLatencyCalibration()
    _publish_environment(calibration)
    _PROCESS_CALIBRATION = calibration
    return calibration
