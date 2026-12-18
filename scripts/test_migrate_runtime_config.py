#!/usr/bin/env python3
"""Tests for migrate_runtime_config CLI-to-config migration."""

from __future__ import annotations

import pytest
from migrate_runtime_config import migrate_cli_args, validate_runtime_config


def test_migrate_cli_args_minimal() -> None:
    """migrate_cli_args produces valid config with minimal args."""
    result = migrate_cli_args(
        ["-m", "model.gguf"],
        model_sha256="a" * 64,
    )
    assert result["schema_version"] == 1
    assert result["model"]["path"] == "model.gguf"
    assert result["model"]["sha256"] == "a" * 64
    assert result["selection"]["backend"] == "cpu"
    assert result["selection"]["device_uuid"] is None


def test_migrate_cli_args_invalid_sha256() -> None:
    """migrate_cli_args rejects invalid SHA-256."""
    with pytest.raises(ValueError, match="verified lowercase model SHA-256"):
        migrate_cli_args(["-m", "model.gguf"], model_sha256="invalid")


def test_migrate_cli_args_invalid_backend() -> None:
    """migrate_cli_args rejects unsupported backend."""
    with pytest.raises(ValueError, match="unsupported backend"):
        migrate_cli_args(
            ["-m", "model.gguf"],
            model_sha256="a" * 64,
            backend="invalid",
        )


def test_migrate_cli_args_cpu_with_device_uuid() -> None:
    """migrate_cli_args rejects device UUID for CPU backend."""
    with pytest.raises(ValueError, match="CPU backend must not specify"):
        migrate_cli_args(
            ["-m", "model.gguf"],
            model_sha256="a" * 64,
            backend="cpu",
            device_uuid="GPU-12345678-1234-1234-1234-123456789012",
        )


def test_migrate_cli_args_cuda_without_device_uuid() -> None:
    """migrate_cli_args requires device UUID for CUDA backend."""
    with pytest.raises(ValueError, match="CUDA backend requires"):
        migrate_cli_args(
            ["-m", "model.gguf"],
            model_sha256="a" * 64,
            backend="cuda-sm80",
        )


def test_migrate_cli_args_cuda_invalid_device_uuid() -> None:
    """migrate_cli_args rejects invalid device UUID format."""
    with pytest.raises(ValueError, match="CUDA backend requires"):
        migrate_cli_args(
            ["-m", "model.gguf"],
            model_sha256="a" * 64,
            backend="cuda-sm80",
            device_uuid="invalid",
        )


def test_migrate_cli_args_threads_auto() -> None:
    """migrate_cli_args accepts threads='auto'."""
    result = migrate_cli_args(
        ["-m", "model.gguf", "-t", "auto"],
        model_sha256="a" * 64,
    )
    assert result["runtime"]["threads"] == "auto"


def test_migrate_cli_args_threads_integer() -> None:
    """migrate_cli_args accepts integer threads."""
    result = migrate_cli_args(
        ["-m", "model.gguf", "-t", "4"],
        model_sha256="a" * 64,
    )
    assert result["runtime"]["threads"] == 4


def test_migrate_cli_args_threads_invalid() -> None:
    """migrate_cli_args rejects invalid threads."""
    with pytest.raises(ValueError, match="threads must be 'auto' or an integer"):
        migrate_cli_args(
            ["-m", "model.gguf", "-t", "invalid"],
            model_sha256="a" * 64,
        )


def test_migrate_cli_args_threads_out_of_range() -> None:
    """migrate_cli_args rejects threads out of range."""
    with pytest.raises(ValueError, match="threads must be between 1 and 256"):
        migrate_cli_args(
            ["-m", "model.gguf", "-t", "0"],
            model_sha256="a" * 64,
        )


def test_migrate_cli_args_context_tokens() -> None:
    """migrate_cli_args accepts context tokens."""
    result = migrate_cli_args(
        ["-m", "model.gguf", "-c", "4096"],
        model_sha256="a" * 64,
    )
    assert result["runtime"]["context_tokens"] == 4096


def test_migrate_cli_args_context_tokens_out_of_range() -> None:
    """migrate_cli_args rejects context tokens out of range."""
    with pytest.raises(ValueError, match="context must be between 1 and 32768"):
        migrate_cli_args(
            ["-m", "model.gguf", "-c", "0"],
            model_sha256="a" * 64,
        )


def test_migrate_cli_args_max_new_tokens() -> None:
    """migrate_cli_args accepts max new tokens."""
    result = migrate_cli_args(
        ["-m", "model.gguf", "-n", "256"],
        model_sha256="a" * 64,
    )
    assert result["runtime"]["max_new_tokens"] == 256


def test_migrate_cli_args_temperature() -> None:
    """migrate_cli_args accepts temperature."""
    result = migrate_cli_args(
        ["-m", "model.gguf", "--temp", "0.7"],
        model_sha256="a" * 64,
    )
    assert result["sampling"]["temperature"] == 0.7


def test_migrate_cli_args_temperature_out_of_range() -> None:
    """migrate_cli_args rejects temperature out of range."""
    with pytest.raises(ValueError, match="temperature must be between 0 and 2"):
        migrate_cli_args(
            ["-m", "model.gguf", "--temp", "3.0"],
            model_sha256="a" * 64,
        )


def test_migrate_cli_args_top_p() -> None:
    """migrate_cli_args accepts top-p."""
    result = migrate_cli_args(
        ["-m", "model.gguf", "--topp", "0.9"],
        model_sha256="a" * 64,
    )
    assert result["sampling"]["top_p"] == 0.9


def test_migrate_cli_args_top_p_out_of_range() -> None:
    """migrate_cli_args rejects top-p out of range."""
    with pytest.raises(ValueError, match="top-p must be greater than 0"):
        migrate_cli_args(
            ["-m", "model.gguf", "--topp", "0.0"],
            model_sha256="a" * 64,
        )


def test_migrate_cli_args_seed() -> None:
    """migrate_cli_args accepts seed."""
    result = migrate_cli_args(
        ["-m", "model.gguf", "--seed", "123"],
        model_sha256="a" * 64,
    )
    assert result["sampling"]["seed"] == 123


def test_migrate_cli_args_seed_out_of_range() -> None:
    """migrate_cli_args rejects seed out of range."""
    with pytest.raises(ValueError, match="seed must be an unsigned 32-bit"):
        migrate_cli_args(
            ["-m", "model.gguf", "--seed", "-1"],
            model_sha256="a" * 64,
        )


def test_migrate_cli_args_think() -> None:
    """migrate_cli_args accepts --think flag."""
    result = migrate_cli_args(
        ["-m", "model.gguf", "--think"],
        model_sha256="a" * 64,
    )
    assert result["sampling"]["think"] is True


def test_validate_runtime_config_valid() -> None:
    """validate_runtime_config returns no errors for valid config."""
    config = {
        "schema_version": 1,
        "policy": {"mode": "manual"},
        "model": {"path": "model.gguf", "sha256": "a" * 64},
        "selection": {"backend": "cpu", "device_uuid": None},
        "runtime": {"threads": "auto", "context_tokens": 2048, "max_new_tokens": 128},
        "sampling": {"temperature": 0.0, "top_p": 0.95, "seed": 42, "think": False},
    }
    errors = validate_runtime_config(config)
    assert errors == []


def test_validate_runtime_config_missing_schema_version() -> None:
    """validate_runtime_config rejects missing schema_version."""
    config = {
        "policy": {"mode": "manual"},
        "model": {"path": "model.gguf", "sha256": "a" * 64},
        "selection": {"backend": "cpu", "device_uuid": None},
        "runtime": {"threads": "auto", "context_tokens": 2048, "max_new_tokens": 128},
        "sampling": {"temperature": 0.0, "top_p": 0.95, "seed": 42, "think": False},
    }
    errors = validate_runtime_config(config)
    assert any("schema_version" in e for e in errors)


def test_validate_runtime_config_invalid_schema_version() -> None:
    """validate_runtime_config rejects invalid schema_version."""
    config = {
        "schema_version": 2,
        "policy": {"mode": "manual"},
        "model": {"path": "model.gguf", "sha256": "a" * 64},
        "selection": {"backend": "cpu", "device_uuid": None},
        "runtime": {"threads": "auto", "context_tokens": 2048, "max_new_tokens": 128},
        "sampling": {"temperature": 0.0, "top_p": 0.95, "seed": 42, "think": False},
    }
    errors = validate_runtime_config(config)
    assert any("schema_version" in e for e in errors)


def test_validate_runtime_config_invalid_backend() -> None:
    """validate_runtime_config rejects invalid backend."""
    config = {
        "schema_version": 1,
        "policy": {"mode": "manual"},
        "model": {"path": "model.gguf", "sha256": "a" * 64},
        "selection": {"backend": "invalid", "device_uuid": None},
        "runtime": {"threads": "auto", "context_tokens": 2048, "max_new_tokens": 128},
        "sampling": {"temperature": 0.0, "top_p": 0.95, "seed": 42, "think": False},
    }
    errors = validate_runtime_config(config)
    assert any("backend" in e for e in errors)


def test_validate_runtime_config_cpu_with_device_uuid() -> None:
    """validate_runtime_config rejects device UUID for CPU backend."""
    config = {
        "schema_version": 1,
        "policy": {"mode": "manual"},
        "model": {"path": "model.gguf", "sha256": "a" * 64},
        "selection": {"backend": "cpu", "device_uuid": "GPU-12345678-1234-1234-1234-123456789012"},
        "runtime": {"threads": "auto", "context_tokens": 2048, "max_new_tokens": 128},
        "sampling": {"temperature": 0.0, "top_p": 0.95, "seed": 42, "think": False},
    }
    errors = validate_runtime_config(config)
    assert any("device_uuid" in e for e in errors)


def test_validate_runtime_config_cuda_without_device_uuid() -> None:
    """validate_runtime_config requires device UUID for CUDA backend."""
    config = {
        "schema_version": 1,
        "policy": {"mode": "manual"},
        "model": {"path": "model.gguf", "sha256": "a" * 64},
        "selection": {"backend": "cuda-sm80", "device_uuid": None},
        "runtime": {"threads": "auto", "context_tokens": 2048, "max_new_tokens": 128},
        "sampling": {"temperature": 0.0, "top_p": 0.95, "seed": 42, "think": False},
    }
    errors = validate_runtime_config(config)
    assert any("device_uuid" in e for e in errors)


def test_validate_runtime_config_threads_out_of_range() -> None:
    """validate_runtime_config rejects threads out of range."""
    config = {
        "schema_version": 1,
        "policy": {"mode": "manual"},
        "model": {"path": "model.gguf", "sha256": "a" * 64},
        "selection": {"backend": "cpu", "device_uuid": None},
        "runtime": {"threads": 0, "context_tokens": 2048, "max_new_tokens": 128},
        "sampling": {"temperature": 0.0, "top_p": 0.95, "seed": 42, "think": False},
    }
    errors = validate_runtime_config(config)
    assert any("threads" in e for e in errors)


def test_validate_runtime_config_temperature_out_of_range() -> None:
    """validate_runtime_config rejects temperature out of range."""
    config = {
        "schema_version": 1,
        "policy": {"mode": "manual"},
        "model": {"path": "model.gguf", "sha256": "a" * 64},
        "selection": {"backend": "cpu", "device_uuid": None},
        "runtime": {"threads": "auto", "context_tokens": 2048, "max_new_tokens": 128},
        "sampling": {"temperature": 3.0, "top_p": 0.95, "seed": 42, "think": False},
    }
    errors = validate_runtime_config(config)
    assert any("temperature" in e for e in errors)


def test_validate_runtime_config_top_p_out_of_range() -> None:
    """validate_runtime_config rejects top-p out of range."""
    config = {
        "schema_version": 1,
        "policy": {"mode": "manual"},
        "model": {"path": "model.gguf", "sha256": "a" * 64},
        "selection": {"backend": "cpu", "device_uuid": None},
        "runtime": {"threads": "auto", "context_tokens": 2048, "max_new_tokens": 128},
        "sampling": {"temperature": 0.0, "top_p": 0.0, "seed": 42, "think": False},
    }
    errors = validate_runtime_config(config)
    assert any("top_p" in e for e in errors)


def test_validate_runtime_config_seed_out_of_range() -> None:
    """validate_runtime_config rejects seed out of range."""
    config = {
        "schema_version": 1,
        "policy": {"mode": "manual"},
        "model": {"path": "model.gguf", "sha256": "a" * 64},
        "selection": {"backend": "cpu", "device_uuid": None},
        "runtime": {"threads": "auto", "context_tokens": 2048, "max_new_tokens": 128},
        "sampling": {"temperature": 0.0, "top_p": 0.95, "seed": -1, "think": False},
    }
    errors = validate_runtime_config(config)
    assert any("seed" in e for e in errors)


def test_validate_runtime_config_think_not_boolean() -> None:
    """validate_runtime_config rejects non-boolean think."""
    config = {
        "schema_version": 1,
        "policy": {"mode": "manual"},
        "model": {"path": "model.gguf", "sha256": "a" * 64},
        "selection": {"backend": "cpu", "device_uuid": None},
        "runtime": {"threads": "auto", "context_tokens": 2048, "max_new_tokens": 128},
        "sampling": {"temperature": 0.0, "top_p": 0.95, "seed": 42, "think": "yes"},
    }
    errors = validate_runtime_config(config)
    assert any("think" in e for e in errors)
