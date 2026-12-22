"""Tests for session engine_adapter module."""

from __future__ import annotations

from unittest.mock import Mock

from session.engine_adapter import ServerEngineAdapter


def test_server_engine_adapter_initialization() -> None:
    """ServerEngineAdapter initializes with Pool and paths."""
    pool = Mock()
    adapter = ServerEngineAdapter(
        pool=pool,
        model_path="/path/to/model",
        tokenizer_path="/path/to/tokenizer",
        context_capacity=4096,
    )
    assert adapter is not None


def test_server_engine_adapter_identity() -> None:
    """ServerEngineAdapter.identity() returns engine identity."""
    pool = Mock()
    adapter = ServerEngineAdapter(
        pool=pool,
        model_path="/path/to/model",
        tokenizer_path="/path/to/tokenizer",
        context_capacity=4096,
    )
    identity = adapter.identity()
    assert isinstance(identity, dict)
    assert "model_hash" in identity
    assert "tokenizer_hash" in identity


def test_server_engine_adapter_acquire_lease() -> None:
    """ServerEngineAdapter.acquire_lease() acquires exclusive lease."""
    pool = Mock()
    adapter = ServerEngineAdapter(
        pool=pool,
        model_path="/path/to/model",
        tokenizer_path="/path/to/tokenizer",
        context_capacity=4096,
    )
    acquired = adapter.acquire_lease()
    assert acquired is True


def test_server_engine_adapter_release_lease() -> None:
    """ServerEngineAdapter.release_lease() releases the lease."""
    pool = Mock()
    adapter = ServerEngineAdapter(
        pool=pool,
        model_path="/path/to/model",
        tokenizer_path="/path/to/tokenizer",
        context_capacity=4096,
    )
    adapter.acquire_lease()
    adapter.release_lease()
    # Should be able to acquire again
    acquired = adapter.acquire_lease()
    assert acquired is True


def test_server_engine_adapter_kv_boundary() -> None:
    """ServerEngineAdapter.kv_boundary() returns KV cache boundary."""
    pool = Mock()
    adapter = ServerEngineAdapter(
        pool=pool,
        model_path="/path/to/model",
        tokenizer_path="/path/to/tokenizer",
        context_capacity=4096,
    )
    boundary = adapter.kv_boundary()
    assert isinstance(boundary, int)
    assert boundary >= 0


def test_server_engine_adapter_reset() -> None:
    """ServerEngineAdapter.reset() resets engine state."""
    pool = Mock()
    adapter = ServerEngineAdapter(
        pool=pool,
        model_path="/path/to/model",
        tokenizer_path="/path/to/tokenizer",
        context_capacity=4096,
    )
    adapter.reset()
    # Reset should not raise
    assert adapter.kv_boundary() == 0


def test_server_engine_adapter_save_load_kv() -> None:
    """ServerEngineAdapter.save_kv() and load_kv() are no-ops."""
    pool = Mock()
    adapter = ServerEngineAdapter(
        pool=pool,
        model_path="/path/to/model",
        tokenizer_path="/path/to/tokenizer",
        context_capacity=4096,
    )
    # These are no-ops in the adapter
    adapter.save_kv("/tmp/kv.snapshot")
    adapter.load_kv("/tmp/kv.snapshot")
    # Should not raise
    assert True
