#!/usr/bin/env python3
"""Schema and migration tests for runtime configuration v1."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from migrate_runtime_config import migrate_cli_args  # noqa: E402

SCHEMA = ROOT / "docs/formats/runtime-config-v1.schema.json"
EXAMPLES = ROOT / "docs/history/evidence"
MODEL_HASH = "20b8484b445c7632ae8f054131fa5e90bddd06700693aaed854c94f9910d1fd8"


class RuntimeConfigTests(unittest.TestCase):
    def test_examples_validate_against_schema(self) -> None:
        try:
            import jsonschema
        except ImportError:
            self.skipTest("optional jsonschema package is unavailable")
        schema = json.loads(SCHEMA.read_text())
        jsonschema.Draft202012Validator.check_schema(schema)
        validator = jsonschema.Draft202012Validator(
            schema, format_checker=jsonschema.FormatChecker()
        )
        for host in ("cpu", "volta"):
            example = json.loads(
                (EXAMPLES / f"2026-12-08-p5-1-runtime-config-{host}.json").read_text()
            )
            validator.validate(example)

    def test_legacy_cli_options_migrate_without_semantic_changes(self) -> None:
        config = migrate_cli_args(
            [
                "-m",
                "models/qwen3.asmbin",
                "-t",
                "6",
                "-c",
                "256",
                "-n",
                "8",
                "--temp",
                "0.2",
                "--topp",
                "0.9",
                "--seed",
                "7",
                "--think",
            ],
            model_sha256=MODEL_HASH,
        )
        self.assertEqual(
            config["runtime"], {"threads": 6, "context_tokens": 256, "max_new_tokens": 8}
        )
        self.assertEqual(
            config["sampling"], {"temperature": 0.2, "top_p": 0.9, "seed": 7, "think": True}
        )

    def test_legacy_cli_defaults_match_documented_runtime_defaults(self) -> None:
        config = migrate_cli_args(["-m", "models/qwen3.asmbin"], model_sha256=MODEL_HASH)
        self.assertEqual(
            config["runtime"], {"threads": "auto", "context_tokens": 2048, "max_new_tokens": 128}
        )
        self.assertEqual(
            config["sampling"], {"temperature": 0.0, "top_p": 0.95, "seed": 42, "think": False}
        )

    def test_unknown_legacy_flags_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            migrate_cli_args(["-m", "model.asmbin", "--flash-attn"], model_sha256=MODEL_HASH)

    def test_cuda_requires_a_full_device_uuid(self) -> None:
        with self.assertRaises(ValueError):
            migrate_cli_args(["-m", "model.asmbin"], model_sha256=MODEL_HASH, backend="cuda-volta")
        with self.assertRaises(ValueError):
            migrate_cli_args(["-m", "model.asmbin"], model_sha256=MODEL_HASH, device_uuid="GPU-abc")

    def test_invalid_model_identity_and_backend_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            migrate_cli_args(["-m", "model.asmbin"], model_sha256="not-a-hash")
        with self.assertRaises(ValueError):
            migrate_cli_args(["-m", "model.asmbin"], model_sha256=MODEL_HASH, backend="automatic")

    def test_migration_rejects_values_outside_the_v1_schema(self) -> None:
        for args in (
            ["-m", "model.asmbin", "-t", "0"],
            ["-m", "model.asmbin", "-c", "32769"],
            ["-m", "model.asmbin", "--temp", "-0.1"],
            ["-m", "model.asmbin", "--topp", "0"],
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                migrate_cli_args(args, model_sha256=MODEL_HASH)

    def test_schema_rejects_cpu_device_and_out_of_range_context(self) -> None:
        try:
            import jsonschema
        except ImportError:
            self.skipTest("optional jsonschema package is unavailable")
        schema = json.loads(SCHEMA.read_text())
        validator = jsonschema.Draft202012Validator(schema)
        example = json.loads((EXAMPLES / "2026-12-08-p5-1-runtime-config-cpu.json").read_text())
        invalid_device = json.loads(json.dumps(example))
        invalid_device["selection"]["device_uuid"] = "GPU-027a17b6-6c89-5218-6011-b90f4980362d"
        self.assertTrue(list(validator.iter_errors(invalid_device)))
        invalid_context = json.loads(json.dumps(example))
        invalid_context["runtime"]["context_tokens"] = 32769
        self.assertTrue(list(validator.iter_errors(invalid_context)))


if __name__ == "__main__":
    unittest.main()
