#!/usr/bin/env python3
"""Tests for migrate_runtime_config.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Add scripts directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from migrate_runtime_config import migrate_cli_args, validate_runtime_config


class TestMigrateCliArgs:
    """Test migrate_cli_args function."""

    def test_valid_cpu_config(self):
        """Test valid CPU backend configuration."""
        config = migrate_cli_args(
            ["-m", "/path/to/model.gguf"],
            model_sha256="a" * 64,
            backend="cpu",
        )
        assert config["schema_version"] == 1
        assert config["policy"]["mode"] == "manual"
        assert config["model"]["path"] == "/path/to/model.gguf"
        assert config["model"]["sha256"] == "a" * 64
        assert config["selection"]["backend"] == "cpu"
        assert config["selection"]["device_uuid"] is None
        assert config["runtime"]["threads"] == "auto"
        assert config["runtime"]["context_tokens"] == 2048
        assert config["runtime"]["max_new_tokens"] == 128
        assert config["sampling"]["temperature"] == 0.0
        assert config["sampling"]["top_p"] == 0.95
        assert config["sampling"]["seed"] == 42
        assert config["sampling"]["think"] is False

    def test_valid_cuda_sm80_config(self):
        """Test valid CUDA SM80 backend configuration."""
        config = migrate_cli_args(
            ["-m", "/path/to/model.gguf"],
            model_sha256="b" * 64,
            backend="cuda-sm80",
            device_uuid="GPU-12345678-1234-1234-1234-123456789012",
        )
        assert config["selection"]["backend"] == "cuda-sm80"
        assert config["selection"]["device_uuid"] == "GPU-12345678-1234-1234-1234-123456789012"

    def test_valid_cuda_volta_config(self):
        """Test valid CUDA Volta backend configuration."""
        config = migrate_cli_args(
            ["-m", "/path/to/model.gguf"],
            model_sha256="c" * 64,
            backend="cuda-volta",
            device_uuid="GPU-ABCDEFAB-CD-EF-AB-CD-EF-ABCDEFABCDEF",
        )
        assert config["selection"]["backend"] == "cuda-volta"

    def test_invalid_sha256(self):
        """Test invalid SHA-256 hash."""
        with pytest.raises(ValueError, match="a verified lowercase model SHA-256 is required"):
            migrate_cli_args(
                ["-m", "/path/to/model.gguf"],
                model_sha256="invalid",
                backend="cpu",
            )

    def test_unsupported_backend(self):
        """Test unsupported backend."""
        with pytest.raises(ValueError, match="unsupported backend"):
            migrate_cli_args(
                ["-m", "/path/to/model.gguf"],
                model_sha256="a" * 64,
                backend="unsupported",
            )

    def test_cpu_with_device_uuid(self):
        """Test CPU backend with device UUID (should fail)."""
        with pytest.raises(ValueError, match="CPU backend must not specify a device UUID"):
            migrate_cli_args(
                ["-m", "/path/to/model.gguf"],
                model_sha256="a" * 64,
                backend="cpu",
                device_uuid="GPU-12345678-1234-1234-1234-123456789012",
            )

    def test_cuda_without_device_uuid(self):
        """Test CUDA backend without device UUID (should fail)."""
        with pytest.raises(ValueError, match="CUDA backend requires a full GPU UUID"):
            migrate_cli_args(
                ["-m", "/path/to/model.gguf"],
                model_sha256="a" * 64,
                backend="cuda-sm80",
            )

    def test_cuda_with_invalid_device_uuid(self):
        """Test CUDA backend with invalid device UUID format."""
        with pytest.raises(ValueError, match="CUDA backend requires a full GPU UUID"):
            migrate_cli_args(
                ["-m", "/path/to/model.gguf"],
                model_sha256="a" * 64,
                backend="cuda-sm80",
                device_uuid="invalid-uuid",
            )

    def test_custom_threads(self):
        """Test custom thread count."""
        config = migrate_cli_args(
            ["-m", "/path/to/model.gguf", "-t", "8"],
            model_sha256="a" * 64,
            backend="cpu",
        )
        assert config["runtime"]["threads"] == 8

    def test_invalid_threads(self):
        """Test invalid thread count."""
        with pytest.raises(ValueError, match="threads must be between 1 and 256"):
            migrate_cli_args(
                ["-m", "/path/to/model.gguf", "-t", "300"],
                model_sha256="a" * 64,
                backend="cpu",
            )

    def test_non_integer_threads(self):
        """Test non-integer thread count."""
        with pytest.raises(ValueError, match="threads must be 'auto' or an integer"):
            migrate_cli_args(
                ["-m", "/path/to/model.gguf", "-t", "invalid"],
                model_sha256="a" * 64,
                backend="cpu",
            )

    def test_custom_context_tokens(self):
        """Test custom context tokens."""
        config = migrate_cli_args(
            ["-m", "/path/to/model.gguf", "-c", "4096"],
            model_sha256="a" * 64,
            backend="cpu",
        )
        assert config["runtime"]["context_tokens"] == 4096

    def test_invalid_context_tokens(self):
        """Test invalid context tokens."""
        with pytest.raises(ValueError, match="context must be between 1 and 32768 tokens"):
            migrate_cli_args(
                ["-m", "/path/to/model.gguf", "-c", "40000"],
                model_sha256="a" * 64,
                backend="cpu",
            )

    def test_custom_max_new_tokens(self):
        """Test custom max new tokens."""
        config = migrate_cli_args(
            ["-m", "/path/to/model.gguf", "-n", "256"],
            model_sha256="a" * 64,
            backend="cpu",
        )
        assert config["runtime"]["max_new_tokens"] == 256

    def test_invalid_max_new_tokens(self):
        """Test invalid max new tokens."""
        with pytest.raises(ValueError, match="max generated tokens must be between 1 and 32768"):
            migrate_cli_args(
                ["-m", "/path/to/model.gguf", "-n", "40000"],
                model_sha256="a" * 64,
                backend="cpu",
            )

    def test_custom_temperature(self):
        """Test custom temperature."""
        config = migrate_cli_args(
            ["-m", "/path/to/model.gguf", "--temp", "0.7"],
            model_sha256="a" * 64,
            backend="cpu",
        )
        assert config["sampling"]["temperature"] == 0.7

    def test_invalid_temperature(self):
        """Test invalid temperature."""
        with pytest.raises(ValueError, match="temperature must be between 0 and 2"):
            migrate_cli_args(
                ["-m", "/path/to/model.gguf", "--temp", "3.0"],
                model_sha256="a" * 64,
                backend="cpu",
            )

    def test_custom_top_p(self):
        """Test custom top-p."""
        config = migrate_cli_args(
            ["-m", "/path/to/model.gguf", "--topp", "0.8"],
            model_sha256="a" * 64,
            backend="cpu",
        )
        assert config["sampling"]["top_p"] == 0.8

    def test_invalid_top_p(self):
        """Test invalid top-p."""
        with pytest.raises(ValueError, match="top-p must be greater than 0 and at most 1"):
            migrate_cli_args(
                ["-m", "/path/to/model.gguf", "--topp", "1.5"],
                model_sha256="a" * 64,
                backend="cpu",
            )

    def test_custom_seed(self):
        """Test custom seed."""
        config = migrate_cli_args(
            ["-m", "/path/to/model.gguf", "--seed", "123"],
            model_sha256="a" * 64,
            backend="cpu",
        )
        assert config["sampling"]["seed"] == 123

    def test_invalid_seed(self):
        """Test invalid seed."""
        with pytest.raises(ValueError, match="seed must be an unsigned 32-bit integer"):
            migrate_cli_args(
                ["-m", "/path/to/model.gguf", "--seed", "-1"],
                model_sha256="a" * 64,
                backend="cpu",
            )

    def test_think_flag(self):
        """Test think flag."""
        config = migrate_cli_args(
            ["-m", "/path/to/model.gguf", "--think"],
            model_sha256="a" * 64,
            backend="cpu",
        )
        assert config["sampling"]["think"] is True

    def test_missing_model_path(self):
        """Test missing model path."""
        with pytest.raises(ValueError):
            migrate_cli_args(
                [],
                model_sha256="a" * 64,
                backend="cpu",
            )


class TestValidateRuntimeConfig:
    """Test validate_runtime_config function."""

    def test_valid_config(self):
        """Test valid configuration."""
        config = {
            "schema_version": 1,
            "policy": {"mode": "manual"},
            "model": {"path": "/path/to/model.gguf", "sha256": "a" * 64},
            "selection": {"backend": "cpu", "device_uuid": None},
            "runtime": {"threads": "auto", "context_tokens": 2048, "max_new_tokens": 128},
            "sampling": {"temperature": 0.0, "top_p": 0.95, "seed": 42, "think": False},
        }
        errors = validate_runtime_config(config)
        assert errors == []

    def test_missing_schema_version(self):
        """Test missing schema version."""
        config = {
            "policy": {"mode": "manual"},
            "model": {"path": "/path/to/model.gguf", "sha256": "a" * 64},
            "selection": {"backend": "cpu", "device_uuid": None},
            "runtime": {"threads": "auto", "context_tokens": 2048, "max_new_tokens": 128},
            "sampling": {"temperature": 0.0, "top_p": 0.95, "seed": 42, "think": False},
        }
        errors = validate_runtime_config(config)
        assert "config.schema_version:required" in errors

    def test_invalid_schema_version(self):
        """Test invalid schema version."""
        config = {
            "schema_version": 2,
            "policy": {"mode": "manual"},
            "model": {"path": "/path/to/model.gguf", "sha256": "a" * 64},
            "selection": {"backend": "cpu", "device_uuid": None},
            "runtime": {"threads": "auto", "context_tokens": 2048, "max_new_tokens": 128},
            "sampling": {"temperature": 0.0, "top_p": 0.95, "seed": 42, "think": False},
        }
        errors = validate_runtime_config(config)
        assert "schema_version:unsupported" in errors

    def test_invalid_policy_mode(self):
        """Test invalid policy mode."""
        config = {
            "schema_version": 1,
            "policy": {"mode": "automatic"},
            "model": {"path": "/path/to/model.gguf", "sha256": "a" * 64},
            "selection": {"backend": "cpu", "device_uuid": None},
            "runtime": {"threads": "auto", "context_tokens": 2048, "max_new_tokens": 128},
            "sampling": {"temperature": 0.0, "top_p": 0.95, "seed": 42, "think": False},
        }
        errors = validate_runtime_config(config)
        assert "policy.mode:unsupported" in errors

    def test_invalid_model_path(self):
        """Test invalid model path."""
        config = {
            "schema_version": 1,
            "policy": {"mode": "manual"},
            "model": {"path": "", "sha256": "a" * 64},
            "selection": {"backend": "cpu", "device_uuid": None},
            "runtime": {"threads": "auto", "context_tokens": 2048, "max_new_tokens": 128},
            "sampling": {"temperature": 0.0, "top_p": 0.95, "seed": 42, "think": False},
        }
        errors = validate_runtime_config(config)
        assert "model.path:required_string" in errors

    def test_invalid_model_sha256(self):
        """Test invalid model SHA-256."""
        config = {
            "schema_version": 1,
            "policy": {"mode": "manual"},
            "model": {"path": "/path/to/model.gguf", "sha256": "invalid"},
            "selection": {"backend": "cpu", "device_uuid": None},
            "runtime": {"threads": "auto", "context_tokens": 2048, "max_new_tokens": 128},
            "sampling": {"temperature": 0.0, "top_p": 0.95, "seed": 42, "think": False},
        }
        errors = validate_runtime_config(config)
        assert "model.sha256:invalid_sha256" in errors

    def test_invalid_backend(self):
        """Test invalid backend."""
        config = {
            "schema_version": 1,
            "policy": {"mode": "manual"},
            "model": {"path": "/path/to/model.gguf", "sha256": "a" * 64},
            "selection": {"backend": "invalid", "device_uuid": None},
            "runtime": {"threads": "auto", "context_tokens": 2048, "max_new_tokens": 128},
            "sampling": {"temperature": 0.0, "top_p": 0.95, "seed": 42, "think": False},
        }
        errors = validate_runtime_config(config)
        assert "selection.backend:unsupported" in errors

    def test_cpu_with_device_uuid(self):
        """Test CPU backend with device UUID."""
        config = {
            "schema_version": 1,
            "policy": {"mode": "manual"},
            "model": {"path": "/path/to/model.gguf", "sha256": "a" * 64},
            "selection": {
                "backend": "cpu",
                "device_uuid": "GPU-12345678-1234-1234-1234-123456789012",
            },
            "runtime": {"threads": "auto", "context_tokens": 2048, "max_new_tokens": 128},
            "sampling": {"temperature": 0.0, "top_p": 0.95, "seed": 42, "think": False},
        }
        errors = validate_runtime_config(config)
        assert "selection.device_uuid:must_be_null_for_cpu" in errors

    def test_cuda_without_device_uuid(self):
        """Test CUDA backend without device UUID."""
        config = {
            "schema_version": 1,
            "policy": {"mode": "manual"},
            "model": {"path": "/path/to/model.gguf", "sha256": "a" * 64},
            "selection": {"backend": "cuda-sm80", "device_uuid": None},
            "runtime": {"threads": "auto", "context_tokens": 2048, "max_new_tokens": 128},
            "sampling": {"temperature": 0.0, "top_p": 0.95, "seed": 42, "think": False},
        }
        errors = validate_runtime_config(config)
        assert "selection.device_uuid:required_gpu_uuid" in errors

    def test_invalid_threads(self):
        """Test invalid threads."""
        config = {
            "schema_version": 1,
            "policy": {"mode": "manual"},
            "model": {"path": "/path/to/model.gguf", "sha256": "a" * 64},
            "selection": {"backend": "cpu", "device_uuid": None},
            "runtime": {"threads": 300, "context_tokens": 2048, "max_new_tokens": 128},
            "sampling": {"temperature": 0.0, "top_p": 0.95, "seed": 42, "think": False},
        }
        errors = validate_runtime_config(config)
        assert "runtime.threads:out_of_range" in errors

    def test_invalid_context_tokens(self):
        """Test invalid context tokens."""
        config = {
            "schema_version": 1,
            "policy": {"mode": "manual"},
            "model": {"path": "/path/to/model.gguf", "sha256": "a" * 64},
            "selection": {"backend": "cpu", "device_uuid": None},
            "runtime": {"threads": "auto", "context_tokens": 40000, "max_new_tokens": 128},
            "sampling": {"temperature": 0.0, "top_p": 0.95, "seed": 42, "think": False},
        }
        errors = validate_runtime_config(config)
        assert "runtime.context_tokens:out_of_range" in errors

    def test_invalid_max_new_tokens(self):
        """Test invalid max new tokens."""
        config = {
            "schema_version": 1,
            "policy": {"mode": "manual"},
            "model": {"path": "/path/to/model.gguf", "sha256": "a" * 64},
            "selection": {"backend": "cpu", "device_uuid": None},
            "runtime": {"threads": "auto", "context_tokens": 2048, "max_new_tokens": 40000},
            "sampling": {"temperature": 0.0, "top_p": 0.95, "seed": 42, "think": False},
        }
        errors = validate_runtime_config(config)
        assert "runtime.max_new_tokens:out_of_range" in errors

    def test_invalid_temperature(self):
        """Test invalid temperature."""
        config = {
            "schema_version": 1,
            "policy": {"mode": "manual"},
            "model": {"path": "/path/to/model.gguf", "sha256": "a" * 64},
            "selection": {"backend": "cpu", "device_uuid": None},
            "runtime": {"threads": "auto", "context_tokens": 2048, "max_new_tokens": 128},
            "sampling": {"temperature": 3.0, "top_p": 0.95, "seed": 42, "think": False},
        }
        errors = validate_runtime_config(config)
        assert "sampling.temperature:out_of_range" in errors

    def test_invalid_top_p(self):
        """Test invalid top-p."""
        config = {
            "schema_version": 1,
            "policy": {"mode": "manual"},
            "model": {"path": "/path/to/model.gguf", "sha256": "a" * 64},
            "selection": {"backend": "cpu", "device_uuid": None},
            "runtime": {"threads": "auto", "context_tokens": 2048, "max_new_tokens": 128},
            "sampling": {"temperature": 0.0, "top_p": 1.5, "seed": 42, "think": False},
        }
        errors = validate_runtime_config(config)
        assert "sampling.top_p:out_of_range" in errors

    def test_invalid_seed(self):
        """Test invalid seed."""
        config = {
            "schema_version": 1,
            "policy": {"mode": "manual"},
            "model": {"path": "/path/to/model.gguf", "sha256": "a" * 64},
            "selection": {"backend": "cpu", "device_uuid": None},
            "runtime": {"threads": "auto", "context_tokens": 2048, "max_new_tokens": 128},
            "sampling": {"temperature": 0.0, "top_p": 0.95, "seed": -1, "think": False},
        }
        errors = validate_runtime_config(config)
        assert "sampling.seed:out_of_range" in errors

    def test_invalid_think(self):
        """Test invalid think flag."""
        config = {
            "schema_version": 1,
            "policy": {"mode": "manual"},
            "model": {"path": "/path/to/model.gguf", "sha256": "a" * 64},
            "selection": {"backend": "cpu", "device_uuid": None},
            "runtime": {"threads": "auto", "context_tokens": 2048, "max_new_tokens": 128},
            "sampling": {"temperature": 0.0, "top_p": 0.95, "seed": 42, "think": "invalid"},
        }
        errors = validate_runtime_config(config)
        assert "sampling.think:expected_boolean" in errors

    def test_unsupported_option(self):
        """Test unsupported option."""
        config = {
            "schema_version": 1,
            "policy": {"mode": "manual"},
            "model": {"path": "/path/to/model.gguf", "sha256": "a" * 64},
            "selection": {"backend": "cpu", "device_uuid": None},
            "runtime": {"threads": "auto", "context_tokens": 2048, "max_new_tokens": 128},
            "sampling": {"temperature": 0.0, "top_p": 0.95, "seed": 42, "think": False},
            "unsupported": "value",
        }
        errors = validate_runtime_config(config)
        assert "config.unsupported:unsupported_option" in errors
