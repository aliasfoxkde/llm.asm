#!/usr/bin/env python3
"""Read-only live host and GPU checks shared by calibration and application."""

from __future__ import annotations

import csv
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any


class LiveCheckError(ValueError):
    """Raised when live machine state does not match the validated profile."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise LiveCheckError(code)


def check_live_cpu(hardware_doc: dict[str, Any], threads: int) -> dict[str, Any]:
    system = hardware_doc.get("system", {})
    cpu = hardware_doc.get("hardware", {}).get("cpu", {})
    _require(platform.machine() == system.get("architecture"), "live_cpu_architecture_mismatch")
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8").lower()
    except OSError as exc:
        raise LiveCheckError("live_cpu_inventory_unavailable") from exc
    expected = str(cpu.get("model", "")).lower().replace("intel xeon", "xeon")
    actual_lines = [
        line.split(":", 1)[1].strip().lower()
        for line in cpuinfo.splitlines()
        if line.startswith("model name")
    ]
    _require(bool(actual_lines), "live_cpu_model_unavailable")
    expected_tokens = [
        token for token in expected.replace("(r)", "").split() if token not in {"cpu", "processor"}
    ]
    normalized_actual = actual_lines[0].replace("(r)", "")
    _require(
        all(token in normalized_actual for token in expected_tokens), "live_cpu_model_mismatch"
    )
    flags_line = next(
        (
            line.split(":", 1)[1].strip().lower()
            for line in cpuinfo.splitlines()
            if line.startswith("flags")
        ),
        "",
    )
    actual_flags = set(flags_line.split())
    isa_flags = {"SSE4.2": "sse4_2", "AVX2": "avx2", "FMA": "fma", "F16C": "f16c"}
    missing = [
        name
        for name in cpu.get("runtime_isa", [])
        if name in isa_flags and isa_flags[name] not in actual_flags
    ]
    _require(not missing, "live_cpu_isa_mismatch:" + ",".join(missing))
    affinity = (
        os.sched_getaffinity(0)
        if hasattr(os, "sched_getaffinity")
        else set(range(os.cpu_count() or 1))
    )
    _require(len(affinity) >= threads, "live_cpu_affinity_too_small")
    return {
        "architecture": platform.machine(),
        "model": actual_lines[0],
        "affinity_cpu_count": len(affinity),
    }


def configured_power_limit_watts(hardware_doc: dict[str, Any], device_uuid: str) -> float:
    observations = hardware_doc.get("runtime_observations", [])
    if not isinstance(observations, list):
        raise LiveCheckError("gpu_runtime_observations_invalid")
    for observation in reversed(observations):
        if not isinstance(observation, dict) or not isinstance(observation.get("gpus"), list):
            continue
        for gpu in observation["gpus"]:
            if not isinstance(gpu, dict):
                continue
            if gpu.get("uuid") == device_uuid:
                value = gpu.get("configured_power_limit_w")
                if isinstance(value, int | float) and not isinstance(value, bool) and value > 0:
                    return float(value)
    raise LiveCheckError("gpu_configured_power_limit_missing_from_hardware_fingerprint")


def check_live_gpu(
    hardware_doc: dict[str, Any], backend: str, device_uuid: str, expected_power_limit: float
) -> dict[str, Any]:
    expected = next(
        (
            gpu
            for gpu in hardware_doc.get("hardware", {}).get("gpus", [])
            if gpu.get("uuid") == device_uuid
        ),
        None,
    )
    _require(isinstance(expected, dict), "gpu_missing_from_hardware_fingerprint")
    assert isinstance(expected, dict)  # narrow for mypy
    backend_record_name = {"cuda-volta": "cuda-volta-qwen3", "cuda-sm80": "cuda"}.get(backend)
    _require(backend_record_name is not None, "live_gpu_backend_unsupported")
    backend_record = next(
        (
            item
            for item in hardware_doc.get("execution_environment", {}).get("backends", [])
            if item.get("name") == backend_record_name
        ),
        None,
    )
    _require(
        isinstance(backend_record, dict) and backend_record.get("status") == "tested",
        "live_gpu_backend_not_validated",
    )
    assert isinstance(backend_record, dict)  # narrow for mypy
    vram_bytes = int(expected.get("vram_bytes", 0))
    _require(vram_bytes > 0, "gpu_vram_missing_from_hardware_fingerprint")

    for attempt in range(5):
        result = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                device_uuid,
                "--query-gpu=uuid,name,compute_cap,memory.total,memory.used,utilization.gpu,power.limit,driver_version",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        _require(result.returncode == 0, "nvidia_smi_gpu_query_failed")
        rows = list(csv.reader(result.stdout.splitlines(), skipinitialspace=True))
        _require(len(rows) == 1 and len(rows[0]) == 8, "nvidia_smi_gpu_query_unexpected_output")
        uuid, name, cc, total_mb, used_mb, utilization, power_limit, driver = rows[0]
        _require(uuid == device_uuid, "live_gpu_uuid_mismatch")
        _require(name == expected.get("name"), "live_gpu_model_mismatch")
        _require(cc == expected.get("compute_capability"), "live_gpu_compute_capability_mismatch")
        _require(driver == backend_record.get("driver_version"), "live_gpu_driver_mismatch")
        _require(
            abs(int(total_mb) * 1024 * 1024 - vram_bytes) <= 0.02 * vram_bytes,
            "live_gpu_memory_mismatch",
        )
        _require(float(power_limit) == float(expected_power_limit), "live_gpu_power_limit_mismatch")
        used_mib = int(used_mb)
        utilization_percent = float(utilization)
        memory_busy = used_mib > max(128, int(total_mb) // 100)
        utilization_busy = utilization_percent > 5

        processes = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                device_uuid,
                "--query-compute-apps=gpu_uuid,pid",
                "--format=csv,noheader",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        _require(processes.returncode == 0, "nvidia_smi_process_query_failed")
        process_present = any(
            line.strip() and line.split(",", 1)[0].strip() == device_uuid
            for line in processes.stdout.splitlines()
        )
        _require(not process_present, "selected_gpu_has_compute_process")
        if memory_busy or utilization_busy:
            if attempt < 4:
                time.sleep(0.5)
                continue
            _require(not utilization_busy, "selected_gpu_not_idle")
            _require(not memory_busy, "selected_gpu_memory_not_idle")
        return {
            "device_uuid": uuid,
            "name": name,
            "compute_capability": cc,
            "driver_version": driver,
            "memory_total_mib": int(total_mb),
            "memory_used_mib": used_mib,
            "utilization_percent": utilization_percent,
            "power_limit_watts": float(power_limit),
            "compute_processes": [],
        }
    raise LiveCheckError("selected_gpu_not_idle")
