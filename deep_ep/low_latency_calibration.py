# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""One-time hardware calibration for the continuous low-latency cost model."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
import warnings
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


CALIBRATION_SCHEMA_VERSION = 4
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
    shadow_plan_us: float = 0.0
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
        if document.get("schema_version") not in (
                2, 3, CALIBRATION_SCHEMA_VERSION):
            return None
        cached_fingerprint = document.get("fingerprint")
        if document.get("schema_version") in (2, 3) and isinstance(
                cached_fingerprint, dict):
            cached_fingerprint = dict(cached_fingerprint)
            cached_fingerprint["schema_version"] = CALIBRATION_SCHEMA_VERSION
        if cached_fingerprint != fingerprint:
            return None
        values = document.get("calibration", {})
        calibration = LowLatencyCalibration(**values, source=f"cache-v{document['schema_version']}")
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


def _measure_local() -> Tuple[float, float]:
    device = torch.device("cuda", torch.cuda.current_device())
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
    scatter_gbps = scatter_source.numel() * scatter_source.element_size() / max(
        scatter_us, 1e-6) / 1000.0
    return pack_gbps, scatter_gbps

def _global_conservative(group: dist.ProcessGroup,
                         values: Sequence[float], op: dist.ReduceOp) -> Tuple[float, ...]:
    tensor = torch.tensor(values, dtype=torch.float32, device="cuda")
    dist.all_reduce(tensor, op=op, group=group)
    return tuple(float(value) for value in tensor.cpu().tolist())


def _finite(value: float, positive: bool = False) -> bool:
    try:
        return math.isfinite(value) and (value > 0.0 if positive else value >= 0.0)
    except (TypeError, ValueError):
        return False


def _globalize_cached_calibration(
        group: dist.ProcessGroup,
        calibration: LowLatencyCalibration) -> LowLatencyCalibration:
    """Agree validity before publishing one cost model on every rank."""
    primary_ok = (calibration.valid and
                  _finite(calibration.pack_gbps, True) and
                  _finite(calibration.scatter_gbps, True))
    fabric_ok = (calibration.shadow_data_plane_valid and
                 _finite(calibration.shadow_transfer_gbps, True) and
                 all(_finite(getattr(calibration, name)) for name in (
                     "shadow_notify_us", "shadow_transfer_fixed_us",
                     "shadow_uncertainty_us", "shadow_small_us",
                     "shadow_large_us")))
    plan_ok = _finite(calibration.shadow_plan_us, True)
    safe = lambda value: value if _finite(value) else 0.0
    reduced_min = _global_conservative(group, (
        float(primary_ok), float(fabric_ok), float(plan_ok),
        safe(calibration.pack_gbps), safe(calibration.scatter_gbps),
        safe(calibration.rdma_gbps), safe(calibration.shadow_transfer_gbps),
    ), dist.ReduceOp.MIN)
    high_names = (
        "plan_launch_us", "rdma_fixed_us", "notify_us", "uncertainty_us",
        "shadow_notify_us", "shadow_transfer_fixed_us", "shadow_uncertainty_us",
        "shadow_small_us", "shadow_large_us", "shadow_plan_us",
    )
    high = dict(zip(high_names, _global_conservative(
        group, tuple(safe(getattr(calibration, name)) for name in high_names),
        dist.ReduceOp.MAX)))
    if reduced_min[2] == 0.0:
        high["shadow_plan_us"] = 0.0
    return replace(
        calibration, **high, valid=reduced_min[0] > 0.0,
        pack_gbps=reduced_min[3], scatter_gbps=reduced_min[4],
        rdma_gbps=reduced_min[5],
        shadow_data_plane_valid=reduced_min[1] > 0.0,
        shadow_transfer_gbps=reduced_min[6], source="cache-global")


def _measure_shadow_data_plane(group: dist.ProcessGroup, runtime):
    values = (False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if runtime is not None:
        try:
            measured = tuple(runtime.measure_low_latency_data_plane())
            if len(measured) in (7, 8):
                values = measured[:7]
        except Exception:
            pass
    sample = LowLatencyCalibration(
        shadow_data_plane_valid=bool(values[0]),
        shadow_notify_us=values[1], shadow_transfer_fixed_us=values[2],
        shadow_transfer_gbps=values[3], shadow_uncertainty_us=values[4],
        shadow_small_us=values[5], shadow_large_us=values[6])
    agreed = _globalize_cached_calibration(group, sample)
    return (
        agreed.shadow_data_plane_valid, agreed.shadow_notify_us,
        agreed.shadow_transfer_fixed_us, agreed.shadow_transfer_gbps,
        agreed.shadow_uncertainty_us, agreed.shadow_small_us,
        agreed.shadow_large_us)


def _measure_plan(group: dist.ProcessGroup, runtime) -> float:
    measured = 0.0
    if runtime is not None:
        try:
            measured = float(runtime.measure_low_latency_plan())
        except Exception:
            pass
    valid = _finite(measured, True)
    # MAX alone would hide a missing/failed measurement on another rank.
    ok, = _global_conservative(group, (float(valid),), dist.ReduceOp.MIN)
    worst, = _global_conservative(
        group, (measured if valid else 0.0,), dist.ReduceOp.MAX)
    return worst if ok > 0.0 else 0.0


def _measure(group: dist.ProcessGroup, runtime=None) -> LowLatencyCalibration:
    try:
        pack_gbps, scatter_gbps = _measure_local()
    except Exception:
        pack_gbps = scatter_gbps = 0.0
    local = LowLatencyCalibration(
        valid=_finite(pack_gbps, True) and _finite(scatter_gbps, True),
        pack_gbps=pack_gbps, scatter_gbps=scatter_gbps)
    agreed = _globalize_cached_calibration(group, local)
    shadow = _measure_shadow_data_plane(group, runtime)
    plan_us = _measure_plan(group, runtime)
    return replace(
        agreed, plan_launch_us=plan_us, rdma_fixed_us=shadow[2],
        rdma_gbps=shadow[3], notify_us=shadow[1], uncertainty_us=shadow[4],
        shadow_data_plane_valid=shadow[0], shadow_notify_us=shadow[1],
        shadow_transfer_fixed_us=shadow[2], shadow_transfer_gbps=shadow[3],
        shadow_uncertainty_us=shadow[4], shadow_small_us=shadow[5],
        shadow_large_us=shadow[6], shadow_plan_us=plan_us, source="measured")


def _publish_environment(calibration: LowLatencyCalibration) -> None:
    use_shadow_data_plane = (
        calibration.valid
        and calibration.shadow_data_plane_valid
        and calibration.shadow_transfer_gbps > 0.0
        and calibration.shadow_plan_us > 0.0
    )
    os.environ["DEEPEP_CALIBRATION_VALID"] = (
        "1" if use_shadow_data_plane else "0"
    )
    os.environ["DEEPEP_CALIBRATION_SOURCE"] = calibration.source
    os.environ["DEEPEP_CALIBRATION_PLAN_LAUNCH_US"] = str(
        calibration.shadow_plan_us)
    os.environ["DEEPEP_CALIBRATION_PACK_GBPS"] = str(calibration.pack_gbps)
    os.environ["DEEPEP_CALIBRATION_SCATTER_GBPS"] = str(calibration.scatter_gbps)
    os.environ["DEEPEP_CALIBRATION_RDMA_FIXED_US"] = str(
        calibration.shadow_transfer_fixed_us)
    os.environ["DEEPEP_CALIBRATION_RDMA_GBPS"] = str(
        calibration.shadow_transfer_gbps)
    os.environ["DEEPEP_CALIBRATION_NOTIFY_US"] = str(
        calibration.shadow_notify_us)
    os.environ["DEEPEP_CALIBRATION_UNCERTAINTY_US"] = str(
        calibration.shadow_uncertainty_us)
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


_PROCESS_CALIBRATION: Optional[LowLatencyCalibration] = None
_PROCESS_CALIBRATION_KEY = None


def _persist_calibration(path, fingerprint, calibration) -> None:
    # Persistence is optional. Never turn a single writer's IO failure into a
    # rank-local Opt/Adaptive protocol change after global agreement.
    try:
        _atomic_write(path, fingerprint, calibration)
    except OSError as exc:
        warnings.warn(f"DeepEP calibration cache write failed: {exc}",
                      RuntimeWarning)


def initialize_low_latency_calibration(
        group: dist.ProcessGroup, runtime=None) -> LowLatencyCalibration:
    global _PROCESS_CALIBRATION, _PROCESS_CALIBRATION_KEY
    key = (id(group), torch.cuda.current_device(), group.size())
    disabled = os.getenv("DEEPEP_CALIBRATION_DISABLE", "0") not in ("", "0")
    force = os.getenv("DEEPEP_CALIBRATION_FORCE", "0") not in ("", "0")
    reusable = (_PROCESS_CALIBRATION is not None and
                key == _PROCESS_CALIBRATION_KEY)
    enabled, reuse, minus_force = _global_conservative(
        group, (float(not disabled), float(reusable), -float(force)),
        dist.ReduceOp.MIN)
    if enabled == 0.0:
        calibration = LowLatencyCalibration(source="disabled-global")
    elif reuse > 0.0:
        calibration = _PROCESS_CALIBRATION
    else:
        fingerprint = path = cached = None
        try:
            fingerprint = _fingerprint(group.size())
            path = _calibration_path(fingerprint)
            if minus_force == 0.0:
                cached = _load_cached(path, fingerprint)
        except (OSError, ValueError, RuntimeError):
            pass
        all_cached, = _global_conservative(
            group, (float(cached is not None),), dist.ReduceOp.MIN)
        needs_write = False
        if all_cached > 0.0:
            calibration = _globalize_cached_calibration(group, cached)
            needs_write = cached.source != "cache-v4"
            # Upgrade each missing measurement independently. In particular,
            # missing Plan must not change a previously measured fabric.
            if not calibration.shadow_data_plane_valid:
                shadow = _measure_shadow_data_plane(group, runtime)
                calibration = replace(
                    calibration, shadow_data_plane_valid=shadow[0],
                    shadow_notify_us=shadow[1], shadow_transfer_fixed_us=shadow[2],
                    shadow_transfer_gbps=shadow[3], shadow_uncertainty_us=shadow[4],
                    shadow_small_us=shadow[5], shadow_large_us=shadow[6],
                    source="cache-global-fabric")
                needs_write = True
            if calibration.shadow_plan_us <= 0.0:
                calibration = replace(
                    calibration, shadow_plan_us=_measure_plan(group, runtime),
                    source=calibration.source + "-plan")
                needs_write = True
        else:
            calibration = _measure(group, runtime)
            needs_write = True
        local_rank = group.rank() % max(torch.cuda.device_count(), 1)
        if (needs_write and local_rank == 0 and calibration.valid and
                path is not None and fingerprint is not None):
            _persist_calibration(path, fingerprint, calibration)
    # Collective failures propagate; they must not become rank-local fallback.
    _publish_environment(calibration)
    _PROCESS_CALIBRATION = calibration
    _PROCESS_CALIBRATION_KEY = key
    return calibration
