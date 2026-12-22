"""Tests for session engine_adapter module."""

from __future__ import annotations

import os
import tempfile
from unittest.mock import Mock

from session.engine_adapter import ServerEngineAdapter
from session.types import GenerationError


def create_mock_pool() -> Mock:
    """Create a mock Pool."""
    pool = Mock()
    engine = Mock()
    engine.generate.return_value = iter(
        [
            ("P", 0),  # Prefill event
            ("T", 101, None),  # Token event
            ("T", 102, None),  # Token event
            ("E", "eos", 2, 1000.0, 2000.0),  # Done event
        ]
    )
    engine.tok = Mock()
    engine.tok.decode.return_value = "test response"
    engine.cached = [1, 2, 3, 4]
    pool.acquire.return_value = engine
    pool.release.return_value = None
    return pool


def test_server_engine_adapter_initialization() -> None:
    """ServerEngineAdapter initializes with pool and paths."""
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = os.path.join(tmpdir, "model.gguf")
        tokenizer_path = os.path.join(tmpdir, "tokenizer.json")
        with open(model_path, "w") as f:
            f.write("test model")
        with open(tokenizer_path, "w") as f:
            f.write("test tokenizer")

        pool = create_mock_pool()
        adapter = ServerEngineAdapter(
            pool=pool,
            model_path=model_path,
            tokenizer_path=tokenizer_path,
            context_capacity=4096,
        )
        assert adapter._context_capacity == 4096
        assert adapter._model_hash != "unknown"
        assert adapter._tokenizer_hash != "unknown"


def test_server_engine_adapter_identity() -> None:
    """ServerEngineAdapter.identity() returns engine identity."""
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = os.path.join(tmpdir, "model.gguf")
        tokenizer_path = os.path.join(tmpdir, "tokenizer.json")
        with open(model_path, "w") as f:
            f.write("test model")
        with open(tokenizer_path, "w") as f:
            f.write("test tokenizer")

        pool = create_mock_pool()
        adapter = ServerEngineAdapter(
            pool=pool,
            model_path=model_path,
            tokenizer_path=tokenizer_path,
            context_capacity=4096,
        )
        identity = adapter.identity()
        assert identity["kv_format"] == "llama.cpp"
        assert identity["context_capacity"] == 4096


def test_server_engine_adapter_acquire_lease() -> None:
    """ServerEngineAdapter.acquire_lease() acquires exclusive lease."""
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = os.path.join(tmpdir, "model.gguf")
        tokenizer_path = os.path.join(tmpdir, "tokenizer.json")
        with open(model_path, "w") as f:
            f.write("test model")
        with open(tokenizer_path, "w") as f:
            f.write("test tokenizer")

        pool = create_mock_pool()
        adapter = ServerEngineAdapter(
            pool=pool,
            model_path=model_path,
            tokenizer_path=tokenizer_path,
            context_capacity=4096,
        )
        assert adapter.acquire_lease()
        assert not adapter.acquire_lease()  # Already held


def test_server_engine_adapter_release_lease() -> None:
    """ServerEngineAdapter.release_lease() releases lease."""
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = os.path.join(tmpdir, "model.gguf")
        tokenizer_path = os.path.join(tmpdir, "tokenizer.json")
        with open(model_path, "w") as f:
            f.write("test model")
        with open(tokenizer_path, "w") as f:
            f.write("test tokenizer")

        pool = create_mock_pool()
        adapter = ServerEngineAdapter(
            pool=pool,
            model_path=model_path,
            tokenizer_path=tokenizer_path,
            context_capacity=4096,
        )
        adapter.acquire_lease()
        adapter.release_lease()
        assert adapter.acquire_lease()  # Can acquire again


def test_server_engine_adapter_generate_without_lease() -> None:
    """ServerEngineAdapter.generate() raises GenerationError without lease."""
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = os.path.join(tmpdir, "model.gguf")
        tokenizer_path = os.path.join(tmpdir, "tokenizer.json")
        with open(model_path, "w") as f:
            f.write("test model")
        with open(tokenizer_path, "w") as f:
            f.write("test tokenizer")

        pool = create_mock_pool()
        adapter = ServerEngineAdapter(
            pool=pool,
            model_path=model_path,
            tokenizer_path=tokenizer_path,
            context_capacity=4096,
        )
        try:
            adapter.generate([1, 2, 3], 100, 0.7, 0.9, 42)
            raise AssertionError("Should have raised GenerationError")
        except GenerationError:
            pass


def test_server_engine_adapter_generate_with_lease() -> None:
    """ServerEngineAdapter.generate() generates response with lease."""
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = os.path.join(tmpdir, "model.gguf")
        tokenizer_path = os.path.join(tmpdir, "tokenizer.json")
        with open(model_path, "w") as f:
            f.write("test model")
        with open(tokenizer_path, "w") as f:
            f.write("test tokenizer")

        pool = create_mock_pool()
        adapter = ServerEngineAdapter(
            pool=pool,
            model_path=model_path,
            tokenizer_path=tokenizer_path,
            context_capacity=4096,
        )
        adapter.acquire_lease()
        result = adapter.generate([1, 2, 3], 100, 0.7, 0.9, 42)
        assert result.text == "test response"
        assert result.finish_reason == "stop"
        assert result.n_tokens == 2


def test_server_engine_adapter_kv_boundary() -> None:
    """ServerEngineAdapter.kv_boundary property returns KV boundary."""
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = os.path.join(tmpdir, "model.gguf")
        tokenizer_path = os.path.join(tmpdir, "tokenizer.json")
        with open(model_path, "w") as f:
            f.write("test model")
        with open(tokenizer_path, "w") as f:
            f.write("test tokenizer")

        pool = create_mock_pool()
        adapter = ServerEngineAdapter(
            pool=pool,
            model_path=model_path,
            tokenizer_path=tokenizer_path,
            context_capacity=4096,
        )
        assert adapter.kv_boundary() == 0


def test_server_engine_adapter_reset() -> None:
    """ServerEngineAdapter.reset() resets KV boundary and lease."""
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = os.path.join(tmpdir, "model.gguf")
        tokenizer_path = os.path.join(tmpdir, "tokenizer.json")
        with open(model_path, "w") as f:
            f.write("test model")
        with open(tokenizer_path, "w") as f:
            f.write("test tokenizer")

        pool = create_mock_pool()
        adapter = ServerEngineAdapter(
            pool=pool,
            model_path=model_path,
            tokenizer_path=tokenizer_path,
            context_capacity=4096,
        )
        adapter.acquire_lease()
        adapter.reset()
        assert adapter.kv_boundary() == 0
        assert adapter.acquire_lease()  # Lease released
