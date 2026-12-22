"""Tests for session adapter module."""

from __future__ import annotations

from session.adapter import FakeEngineAdapter
from session.types import GenerationResult


def test_fake_engine_adapter_identity() -> None:
    """FakeEngineAdapter.identity() returns engine identity."""
    adapter = FakeEngineAdapter()
    identity = adapter.identity()
    assert isinstance(identity, dict)
    assert "model_hash" in identity
    assert "tokenizer_hash" in identity


def test_fake_engine_adapter_acquire_lease() -> None:
    """FakeEngineAdapter.acquire_lease() acquires exclusive lease."""
    adapter = FakeEngineAdapter()
    acquired = adapter.acquire_lease()
    assert acquired is True


def test_fake_engine_adapter_release_lease() -> None:
    """FakeEngineAdapter.release_lease() releases the lease."""
    adapter = FakeEngineAdapter()
    adapter.acquire_lease()
    adapter.release_lease()
    # Should be able to acquire again
    acquired = adapter.acquire_lease()
    assert acquired is True


def test_fake_engine_adapter_generate() -> None:
    """FakeEngineAdapter.generate() produces GenerationResult."""
    adapter = FakeEngineAdapter()
    adapter.acquire_lease()
    result = adapter.generate(
        prompt_ids=[1, 2, 3],
        max_tokens=10,
        temperature=0.7,
        top_p=0.9,
        seed=42,
    )
    assert isinstance(result, GenerationResult)
    assert result.text is not None


def test_fake_engine_adapter_kv_boundary() -> None:
    """FakeEngineAdapter.kv_boundary() returns KV cache boundary."""
    adapter = FakeEngineAdapter()
    boundary = adapter.kv_boundary()
    assert isinstance(boundary, int)
    assert boundary >= 0


def test_fake_engine_adapter_reset() -> None:
    """FakeEngineAdapter.reset() resets engine state."""
    adapter = FakeEngineAdapter()
    adapter.acquire_lease()
    adapter.generate(
        prompt_ids=[1, 2, 3],
        max_tokens=10,
        temperature=0.7,
        top_p=0.9,
        seed=42,
    )
    adapter.reset()
    boundary = adapter.kv_boundary()
    assert boundary == 0


def test_fake_engine_adapter_save_load_kv() -> None:
    """FakeEngineAdapter.save_kv() and load_kv() persist KV cache."""
    import os
    import tempfile

    adapter = FakeEngineAdapter()
    adapter.acquire_lease()
    adapter.generate(
        prompt_ids=[1, 2, 3],
        max_tokens=10,
        temperature=0.7,
        top_p=0.9,
        seed=42,
    )

    with tempfile.NamedTemporaryFile(delete=False) as f:
        path = f.name

    try:
        adapter.save_kv(path)
        adapter.reset()
        adapter.load_kv(path)
        # Fake adapter doesn't actually restore KV state, just tracks calls
        assert adapter.load_count == 1
    finally:
        if os.path.exists(path):
            os.unlink(path)
