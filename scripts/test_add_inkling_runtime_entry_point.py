#!/usr/bin/env python3
"""Deterministic tests for the CLI entry point."""

from __future__ import annotations

import unittest
from pathlib import Path

from add_inkling_runtime_entry_point import (
    ModelConfig,
    RuntimeConfig,
    create_runtime,
    load_model_config,
    validate_model_config,
)


class RuntimeEntryPointTest(unittest.TestCase):
    def test_load_model_config_qwen3(self) -> None:
        path = Path("/tmp/qwen3-model.gguf")
        config = load_model_config(path)
        self.assertEqual(config.family, "qwen3")
        self.assertEqual(config.name, "qwen3-model")

    def test_load_model_config_inkling(self) -> None:
        path = Path("/tmp/inkling-model.gguf")
        config = load_model_config(path)
        self.assertEqual(config.family, "inkling")
        self.assertEqual(config.name, "inkling-model")

    def test_load_model_config_unsupported(self) -> None:
        path = Path("/tmp/unknown-model.gguf")
        config = load_model_config(path)
        self.assertEqual(config.family, "unsupported")

    def test_validate_model_config_qwen3(self) -> None:
        config = ModelConfig(name="test", family="qwen3", artifact_path=Path("/tmp/test.gguf"))
        validate_model_config(config)  # Should not raise

    def test_validate_model_config_inkling(self) -> None:
        config = ModelConfig(name="test", family="inkling", artifact_path=Path("/tmp/test.gguf"))
        validate_model_config(config)  # Should not raise

    def test_validate_model_config_unsupported(self) -> None:
        config = ModelConfig(
            name="test", family="unsupported", artifact_path=Path("/tmp/test.gguf")
        )
        with self.assertRaises(ValueError) as ctx:
            validate_model_config(config)
        self.assertIn("Unsupported model family", str(ctx.exception))

    def test_create_runtime_qwen3(self) -> None:
        model_config = ModelConfig(
            name="test", family="qwen3", artifact_path=Path("/tmp/test.gguf")
        )
        runtime_config = RuntimeConfig(model=model_config, max_tokens=50)
        runtime = create_runtime(runtime_config)
        self.assertEqual(runtime["family"], "qwen3")
        self.assertEqual(runtime["max_tokens"], 50)

    def test_create_runtime_inkling(self) -> None:
        model_config = ModelConfig(
            name="test", family="inkling", artifact_path=Path("/tmp/test.gguf")
        )
        runtime_config = RuntimeConfig(model=model_config, max_tokens=100)
        runtime = create_runtime(runtime_config)
        self.assertEqual(runtime["family"], "inkling")
        self.assertEqual(runtime["max_tokens"], 100)

    def test_create_runtime_unsupported(self) -> None:
        model_config = ModelConfig(
            name="test", family="unsupported", artifact_path=Path("/tmp/test.gguf")
        )
        runtime_config = RuntimeConfig(model=model_config)
        with self.assertRaises(ValueError):
            create_runtime(runtime_config)

    def test_qwen3_path_unchanged(self) -> None:
        # Verify that Qwen3 path is preserved
        model_config = ModelConfig(
            name="qwen3-test", family="qwen3", artifact_path=Path("/tmp/qwen3.gguf")
        )
        runtime_config = RuntimeConfig(model=model_config)
        runtime = create_runtime(runtime_config)
        self.assertEqual(runtime["family"], "qwen3")
        self.assertIn("artifact", runtime)


if __name__ == "__main__":
    unittest.main()
