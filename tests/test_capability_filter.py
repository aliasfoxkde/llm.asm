#!/usr/bin/env python3
"""Tests for capability_filter.py fail-closed capability checks."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from capability_filter import check_candidate, version_tuple


def _hardware(cpu_isa=None, memory_bytes=1024, gpus=None):
    return {
        "cpu": {"runtime_isa": cpu_isa or []},
        "memory_bytes": memory_bytes,
        "gpus": gpus or [],
    }


def _environment(backends=None):
    return {"backends": backends or []}


def _model(architecture=None, layers=None):
    arch = {}
    if architecture:
        arch["name"] = architecture
    if layers is not None:
        arch["layers"] = layers
    return {"architecture": arch}


class TestVersionTuple:
    def test_simple_version(self):
        assert version_tuple("1.2.3") == (1, 2, 3)

    def test_version_with_text(self):
        assert version_tuple("v1.2.3-beta") == (1, 2, 3)

    def test_no_numbers(self):
        assert version_tuple("abc") is None

    def test_empty_string(self):
        assert version_tuple("") is None

    def test_single_number(self):
        assert version_tuple("535") == (535,)


class TestCheckCandidateCpuIsa:
    def test_cpu_isa_missing(self):
        candidate = {"requirements": {"cpu_isa_all": ["AVX512F"]}}
        hardware = _hardware(cpu_isa=["AVX2"])
        reasons = check_candidate(candidate, hardware, _environment(), _model(), {})
        assert "cpu_isa_missing:AVX512F" in reasons

    def test_cpu_isa_present(self):
        candidate = {"requirements": {"cpu_isa_all": ["AVX2"]}}
        hardware = _hardware(cpu_isa=["AVX2", "SSE4.2"])
        reasons = check_candidate(candidate, hardware, _environment(), _model(), {})
        assert "cpu_isa_missing:AVX2" not in reasons

    def test_multiple_isa_missing(self):
        candidate = {"requirements": {"cpu_isa_all": ["AVX2", "AVX512F"]}}
        hardware = _hardware(cpu_isa=["SSE4.2"])
        reasons = check_candidate(candidate, hardware, _environment(), _model(), {})
        assert "cpu_isa_missing:AVX2" in reasons
        assert "cpu_isa_missing:AVX512F" in reasons


class TestCheckCandidateMemory:
    def test_memory_below_minimum(self):
        candidate = {"requirements": {"min_host_memory_bytes": 2048}}
        hardware = _hardware(memory_bytes=1024)
        reasons = check_candidate(candidate, hardware, _environment(), _model(), {})
        assert "host_memory_below_minimum:2048" in reasons

    def test_memory_sufficient(self):
        candidate = {"requirements": {"min_host_memory_bytes": 1024}}
        hardware = _hardware(memory_bytes=2048)
        reasons = check_candidate(candidate, hardware, _environment(), _model(), {})
        assert "host_memory_below_minimum:1024" not in reasons


class TestCheckCandidateGpu:
    def test_no_gpu_satisfies_cc(self):
        candidate = {"requirements": {"min_gpu_compute_capability": "8.0"}}
        hardware = _hardware(
            gpus=[{"uuid": "GPU-1", "compute_capability": "7.0", "vram_bytes": 1024}]
        )
        reasons = check_candidate(candidate, hardware, _environment(), _model(), {})
        assert "no_gpu_satisfies_compute_capability_vram_and_identity" in reasons

    def test_no_gpu_satisfies_vram(self):
        candidate = {"requirements": {"min_gpu_vram_bytes": 2048}}
        hardware = _hardware(
            gpus=[{"uuid": "GPU-1", "compute_capability": "8.0", "vram_bytes": 1024}]
        )
        reasons = check_candidate(candidate, hardware, _environment(), _model(), {})
        assert "no_gpu_satisfies_compute_capability_vram_and_identity" in reasons

    def test_no_gpu_satisfies_uuid(self):
        candidate = {"requirements": {"gpu_uuid": "GPU-999"}}
        hardware = _hardware(
            gpus=[{"uuid": "GPU-1", "compute_capability": "8.0", "vram_bytes": 1024}]
        )
        reasons = check_candidate(candidate, hardware, _environment(), _model(), {})
        assert "no_gpu_satisfies_compute_capability_vram_and_identity" in reasons

    def test_gpu_satisfies_all(self):
        candidate = {
            "requirements": {
                "min_gpu_compute_capability": "7.0",
                "min_gpu_vram_bytes": 1024,
                "gpu_uuid": "GPU-1",
            }
        }
        hardware = _hardware(
            gpus=[{"uuid": "GPU-1", "compute_capability": "8.0", "vram_bytes": 2048}]
        )
        reasons = check_candidate(candidate, hardware, _environment(), _model(), {})
        assert "no_gpu_satisfies_compute_capability_vram_and_identity" not in reasons

    def test_multiple_gpus_picks_first_eligible(self):
        candidate = {"requirements": {"min_gpu_compute_capability": "7.0"}}
        hardware = _hardware(
            gpus=[
                {"uuid": "GPU-1", "compute_capability": "6.0", "vram_bytes": 1024},
                {"uuid": "GPU-2", "compute_capability": "8.0", "vram_bytes": 1024},
            ]
        )
        reasons = check_candidate(candidate, hardware, _environment(), _model(), {})
        assert "no_gpu_satisfies_compute_capability_vram_and_identity" not in reasons


class TestCheckCandidateDriver:
    def test_driver_unavailable(self):
        candidate = {"requirements": {"min_driver_version": "535.0", "driver_backend": "cuda"}}
        reasons = check_candidate(candidate, _hardware(), _environment(), _model(), {})
        assert "driver_version_unavailable_or_below_minimum:535.0" in reasons

    def test_driver_below_minimum(self):
        candidate = {"requirements": {"min_driver_version": "535.0", "driver_backend": "cuda"}}
        environment = _environment(backends=[{"name": "cuda", "driver_version": "530.0"}])
        reasons = check_candidate(candidate, _hardware(), environment, _model(), {})
        assert "driver_version_unavailable_or_below_minimum:535.0" in reasons

    def test_driver_sufficient(self):
        candidate = {"requirements": {"min_driver_version": "530.0", "driver_backend": "cuda"}}
        environment = _environment(backends=[{"name": "cuda", "driver_version": "535.0"}])
        reasons = check_candidate(candidate, _hardware(), environment, _model(), {})
        assert "driver_version_unavailable_or_below_minimum:530.0" not in reasons


class TestCheckCandidateModel:
    def test_architecture_mismatch(self):
        candidate = {"requirements": {"model_architecture": "qwen3"}}
        model = _model(architecture="llama")
        reasons = check_candidate(candidate, _hardware(), _environment(), model, {})
        assert "model_architecture_mismatch:qwen3" in reasons

    def test_architecture_match(self):
        candidate = {"requirements": {"model_architecture": "qwen3"}}
        model = _model(architecture="qwen3")
        reasons = check_candidate(candidate, _hardware(), _environment(), model, {})
        assert "model_architecture_mismatch:qwen3" not in reasons

    def test_layers_unknown(self):
        candidate = {"requirements": {"min_model_layers": 32}}
        model = _model(architecture="qwen3")
        reasons = check_candidate(candidate, _hardware(), _environment(), model, {})
        assert "model_layers_unknown_or_below_minimum:32" in reasons

    def test_layers_below_minimum(self):
        candidate = {"requirements": {"min_model_layers": 32}}
        model = _model(architecture="qwen3", layers=16)
        reasons = check_candidate(candidate, _hardware(), _environment(), model, {})
        assert "model_layers_unknown_or_below_minimum:32" in reasons

    def test_layers_sufficient(self):
        candidate = {"requirements": {"min_model_layers": 32}}
        model = _model(architecture="qwen3", layers=64)
        reasons = check_candidate(candidate, _hardware(), _environment(), model, {})
        assert "model_layers_unknown_or_below_minimum:32" not in reasons


class TestCheckCandidatePhysicalGate:
    def test_gate_not_cleared(self):
        candidate = {"requirements": {"physical_safety_gate": "p0_10_rtx_runtime"}}
        reasons = check_candidate(candidate, _hardware(), _environment(), _model(), {})
        assert "physical_safety_gate_not_cleared:p0_10_rtx_runtime" in reasons

    def test_gate_cleared(self):
        candidate = {"requirements": {"physical_safety_gate": "p0_10_rtx_runtime"}}
        gates = {"p0_10_rtx_runtime": True}
        reasons = check_candidate(candidate, _hardware(), _environment(), _model(), gates)
        assert "physical_safety_gate_not_cleared:p0_10_rtx_runtime" not in reasons

    def test_gate_false(self):
        candidate = {"requirements": {"physical_safety_gate": "p0_10_rtx_runtime"}}
        gates = {"p0_10_rtx_runtime": False}
        reasons = check_candidate(candidate, _hardware(), _environment(), _model(), gates)
        assert "physical_safety_gate_not_cleared:p0_10_rtx_runtime" in reasons


class TestCheckCandidateEligible:
    def test_no_requirements_eligible(self):
        candidate: dict[str, object] = {"requirements": {}}
        reasons = check_candidate(candidate, _hardware(), _environment(), _model(), {})
        assert reasons == []

    def test_all_requirements_met(self):
        candidate = {
            "requirements": {
                "cpu_isa_all": ["AVX2"],
                "min_host_memory_bytes": 1024,
                "min_gpu_compute_capability": "7.0",
                "min_gpu_vram_bytes": 1024,
                "gpu_uuid": "GPU-1",
                "min_driver_version": "530.0",
                "driver_backend": "cuda",
                "model_architecture": "qwen3",
                "min_model_layers": 32,
                "physical_safety_gate": "test_gate",
            }
        }
        hardware = _hardware(
            cpu_isa=["AVX2"],
            memory_bytes=2048,
            gpus=[{"uuid": "GPU-1", "compute_capability": "8.0", "vram_bytes": 2048}],
        )
        environment = _environment(backends=[{"name": "cuda", "driver_version": "535.0"}])
        model = _model(architecture="qwen3", layers=64)
        gates = {"test_gate": True}
        reasons = check_candidate(candidate, hardware, environment, model, gates)
        assert reasons == []
