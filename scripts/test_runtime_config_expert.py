#!/usr/bin/env python3
"""Tests for the allowlisted Expert config editor."""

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
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from runtime_config_cli import (  # noqa: E402
    EXPERT_SUPPORTED_PATHS,
    EXPERT_UNSUPPORTED_CONTROLS,
    apply_expert_overrides,
    canonical_digest,
    main,
)

EVIDENCE = ROOT / "docs/history/evidence"


class ExpertConfigTests(unittest.TestCase):
    config: Any
    defaults: Any

    def setUp(self) -> None:
        self.config = json.loads((EVIDENCE / "2026-12-08-p5-1-runtime-config-cpu.json").read_text())
        self.defaults = copy.deepcopy(self.config)
        self.defaults["runtime"].update(
            {"threads": "auto", "context_tokens": 256, "max_new_tokens": 8}
        )
        self.config["runtime"].update({"threads": 5, "context_tokens": 512, "max_new_tokens": 8})

    def test_supported_overrides_and_reset_to_defaults(self) -> None:
        result, active, resets = apply_expert_overrides(
            self.config,
            self.defaults,
            ["sampling.temperature=0.2", "runtime.context_tokens=1024"],
            ["runtime.threads"],
        )
        self.assertEqual(result["runtime"]["threads"], "auto")
        self.assertEqual(result["runtime"]["context_tokens"], 1024)
        self.assertEqual(result["sampling"]["temperature"], 0.2)
        self.assertEqual(resets, ["runtime.threads"])
        self.assertEqual(active["runtime.context_tokens"], 1024)
        self.assertEqual(active["sampling.temperature"], 0.2)
        self.assertNotIn("runtime.threads", active)

    def test_all_non_supported_tuning_families_are_rejected(self) -> None:
        self.assertTrue(EXPERT_UNSUPPORTED_CONTROLS)
        unsupported_paths = (
            "runtime.cpu_isa",
            "runtime.cpu_affinity",
            "gpu.batch",
            "model.quantization",
            "runtime.kv_cache",
            "runtime.dflash2",
            "runtime.table_cache",
            "runtime.expert_placement",
        )
        for path in unsupported_paths:
            with (
                self.subTest(path=path),
                self.assertRaisesRegex(ValueError, "unsupported_expert_option"),
            ):
                apply_expert_overrides(self.config, self.defaults, [f"{path}=1"], [])
        self.assertTrue(EXPERT_SUPPORTED_PATHS.issuperset({"runtime.threads", "selection.backend"}))

    def test_invalid_values_duplicate_paths_and_override_reset_conflicts_reject(self) -> None:
        with self.assertRaisesRegex(ValueError, "expert_config_invalid"):
            apply_expert_overrides(self.config, self.defaults, ["runtime.threads=0"], [])
        with self.assertRaisesRegex(ValueError, "duplicate_expert_override"):
            apply_expert_overrides(
                self.config, self.defaults, ["runtime.threads=3", "runtime.threads=4"], []
            )
        with self.assertRaisesRegex(ValueError, "expert_override_reset_conflict"):
            apply_expert_overrides(
                self.config, self.defaults, ["runtime.threads=3"], ["runtime.threads"]
            )
        with self.assertRaisesRegex(ValueError, "override_value_must_be_json"):
            apply_expert_overrides(self.config, self.defaults, ["runtime.threads=auto"], [])

    def test_reset_requires_defaults_with_the_same_model_identity(self) -> None:
        defaults = copy.deepcopy(self.defaults)
        defaults["model"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "defaults_model_identity_mismatch"):
            apply_expert_overrides(self.config, defaults, [], ["runtime.threads"])

    def test_expert_cli_returns_validated_reversible_config(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model_file = root / "fixture.asmbin"
            model_file.write_bytes(b"expert config model identity")
            model_sha = hashlib.sha256(model_file.read_bytes()).hexdigest()
            config = copy.deepcopy(self.config)
            defaults = copy.deepcopy(self.defaults)
            for item in (config, defaults):
                item["model"] = {"path": str(model_file), "sha256": model_sha}
            hardware = json.loads(
                (EVIDENCE / "2026-12-08-p4-1-hardware-fingerprint-fedora.json").read_text()
            )
            model = json.loads(
                (EVIDENCE / "2026-12-08-p5-2-model-fingerprint-qwen3.json").read_text()
            )
            model["model"]["weights"][0]["sha256"] = model_sha
            model_sha256 = canonical_digest(model["model"])
            model["fingerprints"]["model_sha256"] = model_sha256
            model["fingerprints"]["runtime_contract_sha256"] = canonical_digest(
                {"model_sha256": model_sha256, "runtime_contract": model["runtime_contract"]}
            )
            paths = {
                name: root / f"{name}.json" for name in ("config", "defaults", "hardware", "model")
            }
            for name, value in (
                ("config", config),
                ("defaults", defaults),
                ("hardware", hardware),
                ("model", model),
            ):
                paths[name].write_text(json.dumps(value))
            output = io.StringIO()
            with (
                mock.patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": ""}),
                contextlib.redirect_stdout(output),
            ):
                code = main(
                    [
                        "expert",
                        "--config",
                        str(paths["config"]),
                        "--defaults",
                        str(paths["defaults"]),
                        "--hardware",
                        str(paths["hardware"]),
                        "--model-fingerprint",
                        str(paths["model"]),
                        "--override",
                        "sampling.temperature=0.2",
                        "--reset",
                        "runtime.threads",
                    ]
                )
        result = json.loads(output.getvalue())
        self.assertEqual(code, 0)
        self.assertEqual(result["schema"], "llm.asm.expert-config-result-v1")
        self.assertEqual(result["status"], "eligible")
        self.assertEqual(result["config"]["runtime"]["threads"], "auto")
        self.assertEqual(result["config"]["sampling"]["temperature"], 0.2)
        self.assertEqual(result["reset_paths"], ["runtime.threads"])
        self.assertEqual(result["application"], "not_applied")
        try:
            from jsonschema import Draft202012Validator, FormatChecker
        except ImportError:
            return
        schema = json.loads((ROOT / "docs/formats/expert-config-result-v1.schema.json").read_text())
        Draft202012Validator.check_schema(schema)
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(result)

    def test_expert_cli_safely_rejects_unsupported_and_malformed_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_path = root / "config.json"
            defaults_path = root / "defaults.json"
            config_path.write_text(json.dumps(self.config))
            defaults_path.write_text(json.dumps(self.defaults))
            output = io.StringIO()
            errors = io.StringIO()
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
                code = main(
                    [
                        "expert",
                        "--config",
                        str(config_path),
                        "--defaults",
                        str(defaults_path),
                        "--hardware",
                        str(EVIDENCE / "2026-12-08-p4-1-hardware-fingerprint-fedora.json"),
                        "--model-fingerprint",
                        str(EVIDENCE / "2026-12-08-p5-2-model-fingerprint-qwen3.json"),
                        "--override",
                        "runtime.cpu_isa=AVX2",
                    ]
                )
        result = json.loads(errors.getvalue())
        self.assertEqual(code, 2)
        self.assertEqual(result["status"], "invalid")
        self.assertIn("unsupported_expert_option:runtime.cpu_isa", result["errors"])


if __name__ == "__main__":
    unittest.main()
