#!/usr/bin/env python3
"""Deterministic P4.3 negative and positive capability-filter cases."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from capability_filter import check_candidate  # noqa: E402

EVIDENCE = ROOT / "docs/history/evidence"


def load(relative: str) -> dict:
    return json.loads((EVIDENCE / relative).read_text())  # type: ignore[no-any-return]


class CapabilityFilterTests(unittest.TestCase):
    fedora: dict[str, Any]
    inkling: dict[str, Any]
    qwen: dict[str, Any]
    t5500: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.t5500 = load("2026-12-08-p4-1-hardware-fingerprint-t5500.json")
        cls.fedora = load("2026-12-08-p4-1-hardware-fingerprint-fedora.json")
        cls.qwen = load("2026-12-08-p4-2-model-fingerprint-qwen4.json")
        cls.inkling = load("2026-12-08-p4-2-model-fingerprint-inkling.json")

    def check(
        self, candidate: dict, hardware_doc: dict, model_doc: dict, gates: dict | None = None
    ) -> list[str]:
        return check_candidate(  # type: ignore[no-any-return]
            candidate,
            hardware_doc["hardware"],
            hardware_doc["execution_environment"],
            model_doc["model"],
            gates or {},
        )

    def test_t5500_rejects_avx2_candidate(self) -> None:
        reasons = self.check({"requirements": {"cpu_isa_all": ["AVX2"]}}, self.t5500, self.inkling)
        self.assertEqual(reasons, ["cpu_isa_missing:AVX2"])

    def test_v100_rejects_cc8_only_candidate(self) -> None:
        reasons = self.check(
            {"requirements": {"min_gpu_compute_capability": "8.0"}}, self.t5500, self.qwen
        )
        self.assertEqual(reasons, ["no_gpu_satisfies_compute_capability_vram_and_identity"])

    def test_valid_sse42_and_volta_operator_candidate_is_eligible(self) -> None:
        candidate = {
            "requirements": {
                "cpu_isa_all": ["SSE4.2"],
                "min_gpu_compute_capability": "7.0",
                "min_gpu_vram_bytes": 8_000_000_000,
            }
        }
        self.assertEqual(self.check(candidate, self.t5500, self.qwen), [])

    def test_memory_model_shape_and_uncleared_safety_fail_closed(self) -> None:
        candidate = {
            "requirements": {
                "min_host_memory_bytes": 200_000_000_000,
                "model_architecture": "inkling2_loop",
                "min_model_layers": 30,
                "physical_safety_gate": "p0_7_expanded_load",
            }
        }
        reasons = self.check(candidate, self.t5500, self.inkling)
        self.assertEqual(
            reasons,
            [
                "host_memory_below_minimum:200000000000",
                "model_layers_unknown_or_below_minimum:30",
                "physical_safety_gate_not_cleared:p0_7_expanded_load",
            ],
        )

    def test_driver_requirement_rejects_missing_or_old_driver(self) -> None:
        candidate = {
            "requirements": {"min_driver_version": "600.0", "driver_backend": "cuda-volta-qwen3"}
        }
        reasons = self.check(candidate, self.t5500, self.qwen)
        self.assertEqual(reasons, ["driver_version_unavailable_or_below_minimum:600.0"])

    def test_model_architecture_mismatch_rejects_candidate(self) -> None:
        candidate = {"requirements": {"model_architecture": "qwen4"}}
        self.assertEqual(
            self.check(candidate, self.t5500, self.qwen), ["model_architecture_mismatch:qwen4"]
        )

    def test_fedora_avx2_candidate_passes_cpu_isa_check(self) -> None:
        candidate = {
            "requirements": {
                "cpu_isa_all": ["AVX2", "FMA"],
                "min_host_memory_bytes": 16_000_000_000,
            }
        }
        self.assertEqual(self.check(candidate, self.fedora, self.inkling), [])


if __name__ == "__main__":
    unittest.main()
