from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = ROOT / "docs" / "formats" / "validation-run-v1.schema.json"
GOLDEN_PATH = ROOT / "docs" / "formats" / "fixtures" / "validation-run-golden.json"
RUNNER = ROOT / "scripts" / "run_validation.py"


def load_schema() -> dict:
    schema: dict = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    return schema


def validate(manifest: dict) -> None:
    import jsonschema

    jsonschema.Draft202012Validator(
        load_schema(), format_checker=jsonschema.FormatChecker()
    ).validate(manifest)


class ValidationRunSchemaTests(unittest.TestCase):
    def test_schema_is_valid_draft202012(self) -> None:
        import jsonschema

        jsonschema.Draft202012Validator.check_schema(load_schema())

    def test_golden_example_validates(self) -> None:
        validate(json.loads(GOLDEN_PATH.read_text(encoding="utf-8")))


class ValidationRunRunnerTests(unittest.TestCase):
    def _run(self, *extra: str) -> dict:
        proc = subprocess.run(
            [sys.executable, str(RUNNER), "--command", "make cpu-regression", *extra],
            capture_output=True,
            text=True,
            check=True,
        )
        manifest: dict = json.loads(proc.stdout)
        return manifest

    def test_runner_emits_schema_valid_manifest(self) -> None:
        manifest = self._run("--limit", "threads=6", "--artifact", "build/x.log")
        validate(manifest)
        self.assertEqual(manifest["schema_version"], "llm.asm.validation-run/v1")
        self.assertEqual(manifest["command"], "make cpu-regression")
        self.assertEqual(manifest["status"], "passed")
        self.assertEqual(manifest["exit_code"], 0)
        self.assertIn("host", manifest)
        self.assertIn("toolchain", manifest)

    def test_runner_marks_failed_on_nonzero_exit(self) -> None:
        manifest = self._run("--exit-code", "2")
        validate(manifest)
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["exit_code"], 2)

    def test_runner_includes_model_and_limits(self) -> None:
        manifest = self._run(
            "--model-name",
            "qwen3-0.6b",
            "--model-revision",
            "main",
            "--model-sha256",
            "models/qwen3.asmbin=" + "a" * 64,
            "--limit",
            "max_tokens=8",
        )
        validate(manifest)
        self.assertEqual(manifest["model"]["name"], "qwen3-0.6b")
        self.assertEqual(manifest["model"]["sha256"]["models/qwen3.asmbin"], "a" * 64)
        self.assertEqual(manifest["limits"]["max_tokens"], 8)


if __name__ == "__main__":
    unittest.main()
