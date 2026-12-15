#!/usr/bin/env python3
"""Round-trip and fail-closed tests for provenance-bound profile bundles."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


from runtime_profile_bundle import (  # noqa: E402
    ProfileBundleError,
    export_profile_bundle,
    import_profile_bundle,
    main,
    verify_bundle,
)
from test_runtime_config_cli import RuntimeConfigCliTests  # noqa: E402


class RuntimeProfileBundleTests(unittest.TestCase):
    base: Any
    cpu: Any
    gpu: Any
    inputs: Any
    raw_calibration: Any
    root: Path
    temp: Any

    @classmethod
    def setUpClass(cls) -> None:
        RuntimeConfigCliTests.setUpClass()
        cls.base = RuntimeConfigCliTests()

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.inputs = self.base.recommendation_inputs(self.root)
        self.raw_calibration = json.dumps(self.inputs["calibration"], sort_keys=True).encode()
        self.cpu = self.root / "cpu"
        self.gpu = self.root / "gpu"
        self.cpu.write_bytes(b"deterministic cpu runtime")
        self.gpu.write_bytes(b"deterministic gpu runtime")

    def make_bundle(self) -> dict:
        return export_profile_bundle(  # type: ignore[no-any-return]
            config=self.inputs["config"],
            calibration_sources=[self.raw_calibration],
            hardware_doc=self.inputs["hardware_doc"],
            model_doc=self.inputs["model_doc"],
            physical_gates={},
            verified_model_sha256=self.inputs["verified_model_sha256"],
            cpu_binary_sha256=hashlib.sha256(self.cpu.read_bytes()).hexdigest(),
            gpu_binary_sha256=hashlib.sha256(self.gpu.read_bytes()).hexdigest(),
            visible_gpu_uuids=None,
            source_revision="test-revision",
            created_at_utc="2026-12-08T00:00:00Z",
        )

    def import_bundle(self, bundle: dict) -> dict:
        return import_profile_bundle(  # type: ignore[no-any-return]
            bundle,
            hardware_doc=self.inputs["hardware_doc"],
            model_doc=self.inputs["model_doc"],
            model_file=Path(self.inputs["config"]["model"]["path"]),
            physical_gates={},
            cpu_binary_sha256=hashlib.sha256(self.cpu.read_bytes()).hexdigest(),
            gpu_binary_sha256=hashlib.sha256(self.gpu.read_bytes()).hexdigest(),
            visible_gpu_uuids=None,
        )

    def test_round_trip_revalidates_and_never_applies(self) -> None:
        bundle = self.make_bundle()
        combined, digest = verify_bundle(bundle)
        result = self.import_bundle(bundle)
        self.assertEqual(digest, bundle["calibration_sha256"])
        self.assertTrue(combined["candidates"])
        self.assertEqual(result["status"], "eligible")
        self.assertEqual(result["application"], "not_applied")
        self.assertEqual(result["selected_profile"]["backend"], "cpu")

    def test_tampered_bundle_and_calibration_are_rejected(self) -> None:
        bundle = self.make_bundle()
        changed = copy.deepcopy(bundle)
        changed["config"]["runtime"]["worker_threads"] = 999
        with self.assertRaisesRegex(ProfileBundleError, "bundle_sha256_mismatch"):
            verify_bundle(changed)
        changed = copy.deepcopy(bundle)
        changed["calibration_sources"][0]["json_utf8_base64"] = "e30="
        from runtime_config_cli import canonical_digest

        changed["bundle_sha256"] = canonical_digest(
            {key: value for key, value in changed.items() if key != "bundle_sha256"}
        )
        with self.assertRaisesRegex(ProfileBundleError, "calibration_source_sha256_mismatch"):
            verify_bundle(changed)

    def test_runtime_hash_mismatch_is_ineligible(self) -> None:
        bundle = self.make_bundle()
        self.gpu.write_bytes(b"different gpu runtime")
        result = self.import_bundle(bundle)
        self.assertEqual(result["status"], "ineligible")
        self.assertIn("gpu_runtime_binary_sha256_mismatch", result["rejection_reasons"])
        self.assertEqual(result["application"], "not_applied")

    def test_malformed_nested_fingerprint_fails_closed(self) -> None:
        bundle = self.make_bundle()
        bundle["hardware_fingerprint"]["fingerprints"] = None
        from runtime_config_cli import canonical_digest

        bundle["bundle_sha256"] = canonical_digest(
            {key: value for key, value in bundle.items() if key != "bundle_sha256"}
        )
        with self.assertRaisesRegex(ProfileBundleError, "import_fingerprint_invalid"):
            self.import_bundle(bundle)

    def test_cli_export_and_import_round_trip(self) -> None:
        config = self.root / "config.json"
        hardware = self.root / "hardware.json"
        model = self.root / "model.json"
        calibration = self.root / "calibration.json"
        bundle_path = self.root / "bundle.json"
        config.write_text(json.dumps(self.inputs["config"]))
        hardware.write_text(json.dumps(self.inputs["hardware_doc"]))
        model.write_text(json.dumps(self.inputs["model_doc"]))
        calibration.write_bytes(self.raw_calibration)
        export_output = io.StringIO()
        with contextlib.redirect_stdout(export_output):
            export_status = main(
                [
                    "export",
                    "--config",
                    str(config),
                    "--hardware",
                    str(hardware),
                    "--model-fingerprint",
                    str(model),
                    "--calibration",
                    str(calibration),
                    "--cpu-binary",
                    str(self.cpu),
                    "--gpu-binary",
                    str(self.gpu),
                    "--source-revision",
                    "test-revision",
                ]
            )
        bundle = json.loads(export_output.getvalue())
        bundle_path.write_text(json.dumps(bundle))
        import_output = io.StringIO()
        with contextlib.redirect_stdout(import_output):
            import_status = main(
                [
                    "import",
                    "--bundle",
                    str(bundle_path),
                    "--hardware",
                    str(hardware),
                    "--model-fingerprint",
                    str(model),
                    "--model-file",
                    self.inputs["config"]["model"]["path"],
                    "--cpu-binary",
                    str(self.cpu),
                    "--gpu-binary",
                    str(self.gpu),
                ]
            )
        result = json.loads(import_output.getvalue())
        self.assertEqual(export_status, 0)
        self.assertEqual(import_status, 0)
        self.assertEqual(result["status"], "eligible")


if __name__ == "__main__":
    unittest.main()
