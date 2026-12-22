"""Tests for ServerEngineAdapter.generate with a fake pool/engine."""

from __future__ import annotations

import threading
from typing import Any
from unittest.mock import Mock

import pytest

from session.engine_adapter import ServerEngineAdapter
from session.types import CancelledError, GenerationError, ToolCall


class FakeEngine:
    """Fake engine yielding server.py-style events."""

    def __init__(self, events: list[tuple], tok: Any = None):
        self._events = events
        self.tok = tok or Mock()
        self.tok.decode.return_value = "decoded text"
        self.cached: list[int] | None = None

    def generate(self, *args: Any, **kwargs: Any):
        yield from self._events


class FakePool:
    """Fake pool returning a fixed engine."""

    def __init__(self, engine: FakeEngine):
        self._engine = engine
        self.released: list[FakeEngine] = []

    def acquire(self, prompt_ids: list[int]) -> FakeEngine:
        return self._engine

    def release(self, engine: FakeEngine) -> None:
        self.released.append(engine)


def make_adapter(
    events: list[tuple], context_capacity: int = 4096, extract=None
) -> ServerEngineAdapter:
    engine = FakeEngine(events)
    pool = FakePool(engine)
    adapter = ServerEngineAdapter(
        pool=pool,
        model_path="/nonexistent/model",
        tokenizer_path="/nonexistent/tokenizer",
        context_capacity=context_capacity,
        tokenizer=engine.tok,
        extract_tool_calls=extract,
    )
    return adapter


def test_generate_without_lease_raises() -> None:
    """generate() without a lease raises GenerationError."""
    adapter = make_adapter([("E", "eos", 1, 0, 0)])
    with pytest.raises(GenerationError, match="without lease"):
        adapter.generate([1, 2, 3], 10, 0.7, 0.8, 0)


def test_generate_prompt_too_long_raises() -> None:
    """generate() with prompt >= context capacity raises GenerationError."""
    adapter = make_adapter([("E", "eos", 1, 0, 0)], context_capacity=4)
    adapter.acquire_lease()
    with pytest.raises(GenerationError, match="context is 4"):
        adapter.generate([1, 2, 3, 4], 10, 0.7, 0.8, 0)


def test_generate_success() -> None:
    """generate() returns decoded text and updates KV boundary."""
    events = [
        ("P", 2),
        ("T", 101, None),
        ("T", 102, None),
        ("E", "eos", 2, 100, 50),
    ]
    adapter = make_adapter(events)
    adapter.acquire_lease()
    result = adapter.generate([1, 2, 3], 10, 0.7, 0.8, 0)
    assert result.text == "decoded text"
    assert result.finish_reason == "stop"
    assert result.n_tokens == 2
    assert result.n_cached == 2
    assert adapter.kv_boundary() == 5  # prompt(3) + output(2)


def test_generate_finish_reason_mapping() -> None:
    """generate() maps engine finish reasons."""
    for reason, expected in [
        ("stop", "stop"),
        ("length", "length"),
        ("ctx", "length"),
        ("weird", "length"),
    ]:
        adapter = make_adapter([("E", reason, 1, 0, 0)])
        adapter.acquire_lease()
        result = adapter.generate([1], 10, 0.7, 0.8, 0)
        assert result.finish_reason == expected, reason


def test_generate_cancel_before_start() -> None:
    """generate() raises CancelledError when cancel_event pre-set."""
    adapter = make_adapter([("E", "eos", 1, 0, 0)])
    adapter.acquire_lease()
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(CancelledError):
        adapter.generate([1], 10, 0.7, 0.8, 0, cancel_event=cancel)


def test_generate_cancel_during_generation() -> None:
    """generate() raises CancelledError when cancel_event set mid-stream."""
    cancel = threading.Event()

    class CancellingEngine(FakeEngine):
        def generate(self, *args: Any, **kwargs: Any):
            yield ("P", 0)
            cancel.set()
            yield ("T", 1, None)  # cancellation checked before this event

    pool = FakePool(CancellingEngine([]))
    adapter = ServerEngineAdapter(
        pool=pool,
        model_path="/nonexistent/model",
        tokenizer_path="/nonexistent/tokenizer",
        context_capacity=4096,
    )
    adapter.acquire_lease()
    with pytest.raises(CancelledError):
        adapter.generate([1], 10, 0.7, 0.8, 0, cancel_event=cancel)


def test_generate_engine_error_wrapped() -> None:
    """generate() wraps engine exceptions in GenerationError."""

    class BrokenEngine(FakeEngine):
        def generate(self, *args: Any, **kwargs: Any):
            for _ in ():
                yield
            raise RuntimeError("engine exploded")

    pool = FakePool(BrokenEngine([]))
    adapter = ServerEngineAdapter(
        pool=pool,
        model_path="/nonexistent/model",
        tokenizer_path="/nonexistent/tokenizer",
        context_capacity=4096,
    )
    adapter.acquire_lease()
    with pytest.raises(GenerationError, match="engine exploded"):
        adapter.generate([1], 10, 0.7, 0.8, 0)


def test_generate_tool_calls_extraction() -> None:
    """generate() applies extract_tool_calls and reports tool_calls finish reason."""
    calls = [ToolCall(call_id="c1", name="get_weather", arguments={"city": "SF"}, declared_order=0)]

    def extract(text: str) -> tuple[str, str | None, list[ToolCall]]:
        return ("", "thinking...", calls)

    adapter = make_adapter([("E", "eos", 1, 0, 0)], extract=extract)
    adapter.acquire_lease()
    result = adapter.generate([1], 10, 0.7, 0.8, 0)
    assert result.finish_reason == "tool_calls"
    assert result.tool_calls == calls
    assert result.reasoning == "thinking..."


def test_generate_uses_engine_tok_when_no_tokenizer() -> None:
    """generate() falls back to engine.tok when no tokenizer injected."""
    engine = FakeEngine([("E", "eos", 1, 0, 0)])
    engine.tok.decode.return_value = "from engine tok"
    pool = FakePool(engine)
    adapter = ServerEngineAdapter(
        pool=pool,
        model_path="/nonexistent/model",
        tokenizer_path="/nonexistent/tokenizer",
        context_capacity=4096,
    )
    adapter.acquire_lease()
    result = adapter.generate([1], 10, 0.7, 0.8, 0)
    assert result.text == "from engine tok"


def test_generate_uses_engine_cached_boundary() -> None:
    """generate() uses engine.cached for KV boundary when available."""
    engine = FakeEngine([("E", "eos", 1, 0, 0)])
    engine.cached = [1, 2, 3, 4, 5, 6]
    pool = FakePool(engine)
    adapter = ServerEngineAdapter(
        pool=pool,
        model_path="/nonexistent/model",
        tokenizer_path="/nonexistent/tokenizer",
        context_capacity=4096,
    )
    adapter.acquire_lease()
    adapter.generate([1], 10, 0.7, 0.8, 0)
    assert adapter.kv_boundary() == 6


def test_generate_releases_engine_back_to_pool() -> None:
    """generate() always releases the engine back to the pool."""
    adapter = make_adapter([("E", "eos", 1, 0, 0)])
    adapter.acquire_lease()
    adapter.generate([1], 10, 0.7, 0.8, 0)
    # Pool should have released exactly one engine
    assert len(adapter._pool.released) == 1
