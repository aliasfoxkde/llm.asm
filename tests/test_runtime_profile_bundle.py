#!/usr/bin/env python3
"""Tests for runtime_profile_bundle.py export/import round-trip and revalidation."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from runtime_config_cli import canonical_digest
from runtime_profile_bundle import (
    BUNDLE_SCHEMA,
    IMPORT_SCHEMA,
    ProfileBundleError,
    export_profile_bundle,
    import_profile_bundle,
    verify_bundle,
)

MODEL_SHA = "a" * 64
CPU_BIN = "b" * 64
GPU_BIN = "c" * 64


def _hardware_doc():
    hardware = {"cpu": {"runtime_isa": ["avx2"], "model": "X"}, "gpus": [], "memory_bytes": 1024}
    system = {"os": "linux", "kernel": "6.0", "host_alias": "h"}
    environment = {"backends": [{"name": "cpu", "status": "tested"}]}
    hw_hash = canonical_digest(hardware)
    env_projection = {
        "hardware_sha256": hw_hash,
        "system_software": {"os": "linux", "kernel": "6.0"},
        "execution_environment": environment,
    }
    return {
        "schema": "llm.asm.hardware-fingerprint",
        "version": 1,
        "hardware": hardware,
        "system": system,
        "execution_environment": environment,
        "fingerprints": {
            "hardware_sha256": hw_hash,
            "environment_sha256": canonical_digest(env_projection),
        },
    }


def _model_doc():
    model = {
        "architecture": {"name": "qwen3", "context_limit_tokens": 4096},
        "weights": [{"sha256": MODEL_SHA, "quantization": "Q8_0"}],
    }
    contract = {"note": "c"}
    model_hash = canonical_digest(model)
    return {
        "format": "llm-asm-model-fingerprint-v1",
        "model": model,
        "runtime_contract": contract,
        "fingerprints": {
            "model_sha256": model_hash,
            "runtime_contract_sha256": canonical_digest(
                {"model_sha256": model_hash, "runtime_contract": contract}
            ),
        },
    }


def _calibration(hw, model, model_file_sha=MODEL_SHA):
    tokens = [1, 2, 3]
    candidate = {
        "backend": "cpu",
        "device_uuid": None,
        "threads": 4,
        "generated_token_ids": tokens,
        "token_sequences_consistent": True,
        "runs": [
            {
                "generated_token_ids": tokens,
                "prefill_tokens_per_second": 100.0,
                "decode_tokens_per_second": 50.0,
            }
        ],
        "prefill_tokens_per_second": {"median": 100.0},
        "decode_tokens_per_second": {"median": 50.0},
        "balanced_score": (100.0 * 50.0) ** 0.5,
        "preflight": {
            "status": "eligible",
            "hardware_sha256": hw["fingerprints"]["hardware_sha256"],
            "model_sha256": model_file_sha,
            "selected_backend": "cpu",
            "selected_device_uuid": None,
        },
    }
    return {
        "schema": "llm.asm.first-run-calibration-v1",
        "status": "complete",
        "hardware_sha256": hw["fingerprints"]["hardware_sha256"],
        "model_file_sha256": model_file_sha,
        "model_fingerprint_sha256": model["fingerprints"]["model_sha256"],
        "cpu_binary_sha256": CPU_BIN,
        "probe": {"prompt_token_ids": [10, 11], "context_tokens": 256, "max_new_tokens": 8},
        "candidates": [candidate],
    }


def _config():
    return {
        "schema_version": 1,
        "policy": {"mode": "manual"},
        "model": {"path": "/tmp/model.bin", "sha256": MODEL_SHA},
        "selection": {"backend": "cpu", "device_uuid": None},
        "runtime": {"threads": "auto", "context_tokens": 256, "max_new_tokens": 8},
        "sampling": {"temperature": 0, "top_p": 1.0, "seed": 0, "think": False},
    }


def _export(**overrides):
    hw = _hardware_doc()
    model = _model_doc()
    cal = _calibration(hw, model)
    raw = json.dumps(cal).encode("utf-8")
    kwargs = {
        "config": _config(),
        "calibration_sources": [raw],
        "hardware_doc": hw,
        "model_doc": model,
        "physical_gates": {},
        "verified_model_sha256": MODEL_SHA,
        "cpu_binary_sha256": CPU_BIN,
        "gpu_binary_sha256": None,
        "visible_gpu_uuids": None,
        "source_revision": "deadbeef",
        "created_at_utc": "2026-12-17T00:00:00Z",
    }
    kwargs.update(overrides)
    return export_profile_bundle(**kwargs)


def _model_file(tmp_path: Path):
    path = tmp_path / "model.bin"
    path.write_bytes(b"model-contents")
    return path


class TestExport:
    def test_export_produces_valid_bundle(self):
        bundle = _export()
        assert bundle["schema"] == BUNDLE_SCHEMA
        assert bundle["version"] == 1
        assert bundle["source_revision"] == "deadbeef"
        assert bundle["created_at_utc"] == "2026-12-17T00:00:00Z"
        assert bundle["recommendation"]["status"] == "selected"
        # bundle_sha256 is a valid self-digest
        payload = {k: v for k, v in bundle.items() if k != "bundle_sha256"}
        assert canonical_digest(payload) == bundle["bundle_sha256"]

    def test_export_rejects_invalid_json_source(self):
        with pytest.raises(ProfileBundleError, match="calibration_source_json_invalid"):
            _export(calibration_sources=[b"not json"])

    def test_export_rejects_non_object_source(self):
        with pytest.raises(ProfileBundleError, match="calibration_source_root_invalid"):
            _export(calibration_sources=[b"[1,2,3]"])

    def test_export_rejects_blank_source_revision(self):
        with pytest.raises(ProfileBundleError, match="source_revision_required"):
            _export(source_revision="   ")

    def test_export_rejects_no_eligible_profile(self):
        # Candidate with a broken preflight -> no eligible profile.
        hw = _hardware_doc()
        model = _model_doc()
        cal = _calibration(hw, model)
        cal["candidates"][0]["preflight"]["status"] = "ineligible"
        cal["candidates"][0]["preflight"]["rejection_reasons"] = ["test_gate"]
        with pytest.raises(ProfileBundleError, match="no_eligible_profile_to_export"):
            _export(calibration_sources=[json.dumps(cal).encode("utf-8")])


class TestVerify:
    def test_verify_roundtrip(self):
        bundle = _export()
        combined, digest = verify_bundle(bundle)
        assert combined["status"] == "complete"
        assert digest == bundle["calibration_sha256"]

    def test_verify_rejects_bad_schema(self):
        bundle = _export()
        bundle["schema"] = "wrong"
        with pytest.raises(ProfileBundleError, match="bundle_schema_or_version_invalid"):
            verify_bundle(bundle)

    def test_verify_rejects_bad_version(self):
        bundle = _export()
        bundle["version"] = 2
        with pytest.raises(ProfileBundleError, match="bundle_schema_or_version_invalid"):
            verify_bundle(bundle)

    def test_verify_rejects_blank_revision(self):
        bundle = _export()
        bundle["source_revision"] = ""
        with pytest.raises(ProfileBundleError, match="bundle_source_revision_invalid"):
            verify_bundle(bundle)

    def test_verify_rejects_bad_timestamp(self):
        bundle = _export()
        bundle["created_at_utc"] = 123
        with pytest.raises(ProfileBundleError, match="bundle_timestamp_invalid"):
            verify_bundle(bundle)

    def test_verify_rejects_tampered_bundle(self):
        bundle = _export()
        bundle["config"]["model"]["sha256"] = "f" * 64
        with pytest.raises(ProfileBundleError, match="bundle_sha256_mismatch"):
            verify_bundle(bundle)

    def _resign(self, bundle):
        payload = {k: v for k, v in bundle.items() if k != "bundle_sha256"}
        bundle["bundle_sha256"] = canonical_digest(payload)
        return bundle

    def test_verify_rejects_missing_sources(self):
        bundle = _export()
        bundle["calibration_sources"] = []
        self._resign(bundle)
        with pytest.raises(ProfileBundleError, match="calibration_sources_missing"):
            verify_bundle(bundle)

    def test_verify_rejects_invalid_source_entry(self):
        bundle = _export()
        bundle["calibration_sources"][0]["sha256"] = 123
        self._resign(bundle)
        with pytest.raises(ProfileBundleError, match="calibration_source_invalid"):
            verify_bundle(bundle)

    def test_verify_rejects_bad_base64(self):
        bundle = _export()
        bundle["calibration_sources"][0]["json_utf8_base64"] = "!!!not-base64!!!"
        self._resign(bundle)
        with pytest.raises(ProfileBundleError, match="calibration_source_encoding_invalid"):
            verify_bundle(bundle)

    def test_verify_rejects_source_sha_mismatch(self):
        bundle = _export()
        bundle["calibration_sources"][0]["sha256"] = "d" * 64
        self._resign(bundle)
        with pytest.raises(ProfileBundleError, match="calibration_source_sha256_mismatch"):
            verify_bundle(bundle)

    def test_verify_rejects_calibration_digest_mismatch(self):
        bundle = _export()
        bundle["calibration_sha256"] = "e" * 64
        # Re-sign so bundle_sha256 check passes, isolating the calibration digest check.
        payload = {k: v for k, v in bundle.items() if k != "bundle_sha256"}
        bundle["bundle_sha256"] = canonical_digest(payload)
        with pytest.raises(ProfileBundleError, match="bundle_calibration_digest_mismatch"):
            verify_bundle(bundle)


class TestImport:
    def test_import_eligible_roundtrip(self, tmp_path):
        bundle = _export()
        model_file = _model_file(tmp_path)
        # The bundle's model sha256 must match the file contents.
        model_file.write_bytes(b"")
        # Rebuild bundle so config.model.sha256 matches the actual file.
        file_sha = hashlib.sha256(model_file.read_bytes()).hexdigest()
        hw = _hardware_doc()
        model = _model_doc()
        model["model"]["weights"][0]["sha256"] = file_sha
        model["fingerprints"]["model_sha256"] = canonical_digest(model["model"])
        model["fingerprints"]["runtime_contract_sha256"] = canonical_digest(
            {
                "model_sha256": model["fingerprints"]["model_sha256"],
                "runtime_contract": model["runtime_contract"],
            }
        )
        cal = _calibration(hw, model, model_file_sha=file_sha)
        cfg = _config()
        cfg["model"]["sha256"] = file_sha
        bundle = export_profile_bundle(
            config=cfg,
            calibration_sources=[json.dumps(cal).encode("utf-8")],
            hardware_doc=hw,
            model_doc=model,
            physical_gates={},
            verified_model_sha256=file_sha,
            cpu_binary_sha256=CPU_BIN,
            gpu_binary_sha256=None,
            visible_gpu_uuids=None,
            source_revision="deadbeef",
            created_at_utc="2026-12-17T00:00:00Z",
        )
        result = import_profile_bundle(
            bundle,
            hardware_doc=hw,
            model_doc=model,
            model_file=model_file,
            physical_gates={},
            cpu_binary_sha256=CPU_BIN,
            gpu_binary_sha256=None,
            visible_gpu_uuids=None,
        )
        assert result["schema"] == IMPORT_SCHEMA
        assert result["status"] == "eligible"
        assert result["application"] == "not_applied"
        assert result["selected_profile"] is not None

    def test_import_rejects_hardware_mismatch(self, tmp_path):
        bundle = _export()
        model_file = _model_file(tmp_path)
        # A different but internally consistent hardware doc: same fingerprints shape,
        # different hardware_sha256 than the bundle recorded.
        other_hw = _hardware_doc()
        other_hw["hardware"]["memory_bytes"] = 999999
        other_hw["fingerprints"]["hardware_sha256"] = canonical_digest(other_hw["hardware"])
        other_hw["fingerprints"]["environment_sha256"] = canonical_digest(
            {
                "hardware_sha256": other_hw["fingerprints"]["hardware_sha256"],
                "system_software": {"os": "linux", "kernel": "6.0"},
                "execution_environment": other_hw["execution_environment"],
            }
        )
        result = import_profile_bundle(
            bundle,
            hardware_doc=other_hw,
            model_doc=_model_doc(),
            model_file=model_file,
            physical_gates={},
            cpu_binary_sha256=CPU_BIN,
            gpu_binary_sha256=None,
            visible_gpu_uuids=None,
        )
        assert result["status"] == "ineligible"
        assert "hardware_fingerprint_mismatch" in result["rejection_reasons"]

    def test_import_rejects_cpu_binary_mismatch(self, tmp_path):
        bundle = _export()
        model_file = _model_file(tmp_path)
        result = import_profile_bundle(
            bundle,
            hardware_doc=_hardware_doc(),
            model_doc=_model_doc(),
            model_file=model_file,
            physical_gates={},
            cpu_binary_sha256="f" * 64,
            gpu_binary_sha256=None,
            visible_gpu_uuids=None,
        )
        assert result["status"] == "ineligible"
        assert "cpu_runtime_binary_sha256_mismatch" in result["rejection_reasons"]

    def test_import_rejects_invalid_fingerprint(self, tmp_path):
        bundle = _export()
        model_file = _model_file(tmp_path)
        with pytest.raises(ProfileBundleError, match="import_fingerprint_invalid"):
            import_profile_bundle(
                bundle,
                hardware_doc={"schema": "bad"},
                model_doc=_model_doc(),
                model_file=model_file,
                physical_gates={},
                cpu_binary_sha256=CPU_BIN,
                gpu_binary_sha256=None,
                visible_gpu_uuids=None,
            )

    def test_import_rejects_bad_recommendation(self, tmp_path):
        bundle = _export()
        bundle["recommendation"]["status"] = "no_eligible_candidates"
        payload = {k: v for k, v in bundle.items() if k != "bundle_sha256"}
        bundle["bundle_sha256"] = canonical_digest(payload)
        model_file = _model_file(tmp_path)
        with pytest.raises(ProfileBundleError, match="bundle_recommendation_invalid"):
            import_profile_bundle(
                bundle,
                hardware_doc=_hardware_doc(),
                model_doc=_model_doc(),
                model_file=model_file,
                physical_gates={},
                cpu_binary_sha256=CPU_BIN,
                gpu_binary_sha256=None,
                visible_gpu_uuids=None,
            )
