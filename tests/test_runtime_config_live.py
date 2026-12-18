#!/usr/bin/env python3
"""Tests for runtime_config_live.py live host and GPU checks."""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from runtime_config_live import (
    LiveCheckError,
    check_live_cpu,
    check_live_gpu,
    configured_power_limit_watts,
)


def _hardware_doc(cpu_model="Intel(R) Xeon(R) CPU", isa=None, gpus=None):
    return {
        "system": {"architecture": "x86_64"},
        "hardware": {
            "cpu": {"model": cpu_model, "runtime_isa": isa or []},
            "gpus": gpus or [],
        },
        "execution_environment": {"backends": []},
    }


class TestCheckLiveCpu:
    def test_architecture_mismatch(self):
        doc = _hardware_doc()
        doc["system"]["architecture"] = "aarch64"
        with patch("platform.machine", return_value="x86_64"):
            with pytest.raises(LiveCheckError, match="live_cpu_architecture_mismatch"):
                check_live_cpu(doc, threads=1)

    def test_cpuinfo_unavailable(self):
        doc = _hardware_doc()
        with patch("platform.machine", return_value="x86_64"):
            with patch("pathlib.Path.read_text", side_effect=OSError):
                with pytest.raises(LiveCheckError, match="live_cpu_inventory_unavailable"):
                    check_live_cpu(doc, threads=1)

    def test_cpu_model_unavailable(self):
        doc = _hardware_doc()
        with patch("platform.machine", return_value="x86_64"):
            with patch("pathlib.Path.read_text", return_value="other: value\n"):
                with pytest.raises(LiveCheckError, match="live_cpu_model_unavailable"):
                    check_live_cpu(doc, threads=1)

    def test_cpu_model_mismatch(self):
        doc = _hardware_doc(cpu_model="Intel Core i7")
        cpuinfo = "model name\t: Intel(R) Xeon(R) CPU\nflags\t: avx2\n"
        with patch("platform.machine", return_value="x86_64"):
            with patch("pathlib.Path.read_text", return_value=cpuinfo):
                with pytest.raises(LiveCheckError, match="live_cpu_model_mismatch"):
                    check_live_cpu(doc, threads=1)

    def test_cpu_isa_mismatch(self):
        doc = _hardware_doc(isa=["AVX2"])
        cpuinfo = "model name\t: Intel(R) Xeon(R) CPU\nflags\t: sse4_2\n"
        with patch("platform.machine", return_value="x86_64"):
            with patch("pathlib.Path.read_text", return_value=cpuinfo):
                with pytest.raises(LiveCheckError, match="live_cpu_isa_mismatch"):
                    check_live_cpu(doc, threads=1)

    def test_cpu_affinity_too_small(self):
        doc = _hardware_doc()
        cpuinfo = "model name\t: Intel(R) Xeon(R) CPU\nflags\t: avx2\n"
        with patch("platform.machine", return_value="x86_64"):
            with patch("pathlib.Path.read_text", return_value=cpuinfo):
                with patch("os.sched_getaffinity", return_value={0}):
                    with pytest.raises(LiveCheckError, match="live_cpu_affinity_too_small"):
                        check_live_cpu(doc, threads=4)

    def test_cpu_check_passes(self):
        doc = _hardware_doc(isa=["AVX2"])
        cpuinfo = "model name\t: Intel(R) Xeon(R) CPU\nflags\t: avx2 sse4_2\n"
        with patch("platform.machine", return_value="x86_64"):
            with patch("pathlib.Path.read_text", return_value=cpuinfo):
                with patch("os.sched_getaffinity", return_value={0, 1, 2, 3}):
                    result = check_live_cpu(doc, threads=2)
        assert result["architecture"] == "x86_64"
        assert result["affinity_cpu_count"] == 4


class TestConfiguredPowerLimitWatts:
    def test_power_limit_found(self):
        doc = {
            "runtime_observations": [
                {"gpus": [{"uuid": "GPU-123", "configured_power_limit_w": 250}]},
            ]
        }
        assert configured_power_limit_watts(doc, "GPU-123") == 250.0

    def test_power_limit_missing(self):
        doc: dict[str, object] = {"runtime_observations": []}
        with pytest.raises(
            LiveCheckError, match="gpu_configured_power_limit_missing_from_hardware_fingerprint"
        ):
            configured_power_limit_watts(doc, "GPU-123")

    def test_power_limit_invalid_observations(self):
        doc = {"runtime_observations": "not a list"}
        with pytest.raises(LiveCheckError, match="gpu_runtime_observations_invalid"):
            configured_power_limit_watts(doc, "GPU-123")

    def test_power_limit_zero_rejected(self):
        doc = {
            "runtime_observations": [
                {"gpus": [{"uuid": "GPU-123", "configured_power_limit_w": 0}]},
            ]
        }
        with pytest.raises(
            LiveCheckError, match="gpu_configured_power_limit_missing_from_hardware_fingerprint"
        ):
            configured_power_limit_watts(doc, "GPU-123")

    def test_power_limit_uses_latest_observation(self):
        doc = {
            "runtime_observations": [
                {"gpus": [{"uuid": "GPU-123", "configured_power_limit_w": 200}]},
                {"gpus": [{"uuid": "GPU-123", "configured_power_limit_w": 250}]},
            ]
        }
        assert configured_power_limit_watts(doc, "GPU-123") == 250.0


class TestCheckLiveGpu:
    def test_gpu_missing_from_fingerprint(self):
        doc = _hardware_doc(gpus=[])
        with pytest.raises(LiveCheckError, match="gpu_missing_from_hardware_fingerprint"):
            check_live_gpu(doc, "cuda-volta", "GPU-123", 250.0)

    def test_backend_unsupported(self):
        doc = _hardware_doc(
            gpus=[
                {
                    "uuid": "GPU-123",
                    "name": "V100",
                    "compute_capability": "7.0",
                    "vram_bytes": 16 * 1024 * 1024 * 1024,
                }
            ]
        )
        with pytest.raises(LiveCheckError, match="live_gpu_backend_unsupported"):
            check_live_gpu(doc, "unsupported", "GPU-123", 250.0)

    def test_backend_not_validated(self):
        doc = _hardware_doc(
            gpus=[
                {
                    "uuid": "GPU-123",
                    "name": "V100",
                    "compute_capability": "7.0",
                    "vram_bytes": 16 * 1024 * 1024 * 1024,
                }
            ]
        )
        doc["execution_environment"]["backends"] = [
            {"name": "cuda-volta-qwen3", "status": "untested"}
        ]
        with pytest.raises(LiveCheckError, match="live_gpu_backend_not_validated"):
            check_live_gpu(doc, "cuda-volta", "GPU-123", 250.0)

    def test_vram_missing(self):
        doc = _hardware_doc(
            gpus=[{"uuid": "GPU-123", "name": "V100", "compute_capability": "7.0", "vram_bytes": 0}]
        )
        doc["execution_environment"]["backends"] = [
            {"name": "cuda-volta-qwen3", "status": "tested", "driver_version": "535.129.03"}
        ]
        with pytest.raises(LiveCheckError, match="gpu_vram_missing_from_hardware_fingerprint"):
            check_live_gpu(doc, "cuda-volta", "GPU-123", 250.0)

    def test_nvidia_smi_query_failed(self):
        doc = _hardware_doc(
            gpus=[
                {
                    "uuid": "GPU-123",
                    "name": "V100",
                    "compute_capability": "7.0",
                    "vram_bytes": 16 * 1024 * 1024 * 1024,
                }
            ]
        )
        doc["execution_environment"]["backends"] = [
            {"name": "cuda-volta-qwen3", "status": "tested", "driver_version": "535.129.03"}
        ]
        with patch("subprocess.run") as mock_run:
            mock_run.return_value.returncode = 1
            mock_run.return_value.stdout = ""
            with pytest.raises(LiveCheckError, match="nvidia_smi_gpu_query_failed"):
                check_live_gpu(doc, "cuda-volta", "GPU-123", 250.0)

    def test_uuid_mismatch(self):
        doc = _hardware_doc(
            gpus=[
                {
                    "uuid": "GPU-123",
                    "name": "V100",
                    "compute_capability": "7.0",
                    "vram_bytes": 16 * 1024 * 1024 * 1024,
                }
            ]
        )
        doc["execution_environment"]["backends"] = [
            {"name": "cuda-volta-qwen3", "status": "tested", "driver_version": "535.129.03"}
        ]
        with patch("subprocess.run") as mock_run:
            mock_run.return_value.returncode = 0
            mock_run.return_value.stdout = "GPU-999,V100,7.0,16384,0,0,250,535.129.03\n"
            with pytest.raises(LiveCheckError, match="live_gpu_uuid_mismatch"):
                check_live_gpu(doc, "cuda-volta", "GPU-123", 250.0)

    def test_model_mismatch(self):
        doc = _hardware_doc(
            gpus=[
                {
                    "uuid": "GPU-123",
                    "name": "V100",
                    "compute_capability": "7.0",
                    "vram_bytes": 16 * 1024 * 1024 * 1024,
                }
            ]
        )
        doc["execution_environment"]["backends"] = [
            {"name": "cuda-volta-qwen3", "status": "tested", "driver_version": "535.129.03"}
        ]
        with patch("subprocess.run") as mock_run:
            mock_run.return_value.returncode = 0
            mock_run.return_value.stdout = "GPU-123,A100,7.0,16384,0,0,250,535.129.03\n"
            with pytest.raises(LiveCheckError, match="live_gpu_model_mismatch"):
                check_live_gpu(doc, "cuda-volta", "GPU-123", 250.0)

    def test_power_limit_mismatch(self):
        doc = _hardware_doc(
            gpus=[
                {
                    "uuid": "GPU-123",
                    "name": "V100",
                    "compute_capability": "7.0",
                    "vram_bytes": 16 * 1024 * 1024 * 1024,
                }
            ]
        )
        doc["execution_environment"]["backends"] = [
            {"name": "cuda-volta-qwen3", "status": "tested", "driver_version": "535.129.03"}
        ]
        with patch("subprocess.run") as mock_run:
            mock_run.return_value.returncode = 0
            mock_run.return_value.stdout = "GPU-123,V100,7.0,16384,0,0,300,535.129.03\n"
            with pytest.raises(LiveCheckError, match="live_gpu_power_limit_mismatch"):
                check_live_gpu(doc, "cuda-volta", "GPU-123", 250.0)

    def test_gpu_not_idle(self):
        doc = _hardware_doc(
            gpus=[
                {
                    "uuid": "GPU-123",
                    "name": "V100",
                    "compute_capability": "7.0",
                    "vram_bytes": 16 * 1024 * 1024 * 1024,
                }
            ]
        )
        doc["execution_environment"]["backends"] = [
            {"name": "cuda-volta-qwen3", "status": "tested", "driver_version": "535.129.03"}
        ]
        with patch("subprocess.run") as mock_run:
            # First call: GPU query with high utilization. Second call: no compute processes.
            mock_run.side_effect = [
                type(
                    "R",
                    (),
                    {"returncode": 0, "stdout": "GPU-123,V100,7.0,16384,1000,50,250,535.129.03\n"},
                )(),
                type("R", (), {"returncode": 0, "stdout": ""})(),
            ] * 5
            with patch("time.sleep"):
                with pytest.raises(LiveCheckError, match="selected_gpu_not_idle"):
                    check_live_gpu(doc, "cuda-volta", "GPU-123", 250.0)

    def test_gpu_check_passes(self):
        doc = _hardware_doc(
            gpus=[
                {
                    "uuid": "GPU-123",
                    "name": "V100",
                    "compute_capability": "7.0",
                    "vram_bytes": 16 * 1024 * 1024 * 1024,
                }
            ]
        )
        doc["execution_environment"]["backends"] = [
            {"name": "cuda-volta-qwen3", "status": "tested", "driver_version": "535.129.03"}
        ]
        with patch("subprocess.run") as mock_run:
            # First call: GPU query. Second call: no compute processes.
            mock_run.side_effect = [
                type(
                    "R",
                    (),
                    {"returncode": 0, "stdout": "GPU-123,V100,7.0,16384,0,0,250,535.129.03\n"},
                )(),
                type("R", (), {"returncode": 0, "stdout": ""})(),
            ]
            result = check_live_gpu(doc, "cuda-volta", "GPU-123", 250.0)
        assert result["device_uuid"] == "GPU-123"
        assert result["name"] == "V100"
        assert result["power_limit_watts"] == 250.0
