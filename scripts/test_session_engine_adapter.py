"""Tests for ServerEngineAdapter integration with session coordinator."""

import os
import sys

import pytest

# Add scripts directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from session.coordinator import SessionCoordinator
from session.engine_adapter import ServerEngineAdapter
from session.types import (
    GenerationError,
    GenerationResult,
    SessionIdentity,
)


class MockEngine:
    """Mock engine that simulates server.py Engine behavior."""

    def __init__(self, max_seq=4096):
        self.max_seq = max_seq
        self.tok = MockTokenizer()

    def generate(
        self, prompt_ids, max_tokens, temperature, top_p, seed, penalty, lp_mode, stops, chooser
    ):
        """Simulate engine generation with events."""
        # Prefill event
        yield ("P", len(prompt_ids))

        # Generate some tokens
        for i in range(min(max_tokens, 5)):
            yield ("T", 1000 + i, None)

        # Done event (real Engine protocol: ("E", reason, n_gen, prefill_us, decode_us))
        yield ("E", "eos", 5, 1000, 2000)


class MockTokenizer:
    """Mock tokenizer for testing."""

    def decode(self, ids, skip_special_tokens=True):
        return f"Generated {len(ids)} tokens"


class MockPool:
    """Mock pool that simulates server.py Pool behavior."""

    def __init__(self):
        self.engines = [MockEngine()]
        self._available = True

    def acquire(self, prompt_ids):
        if not self._available:
            raise RuntimeError("No engine available")
        self._available = False
        return self.engines[0]

    def release(self, engine):
        self._available = True


class TestServerEngineAdapter:
    """Test ServerEngineAdapter functionality."""

    def test_identity(self):
        """Test identity computation."""
        pool = MockPool()
        adapter = ServerEngineAdapter(
            pool=pool,
            model_path="/nonexistent/model.gguf",
            tokenizer_path="/nonexistent/tokenizer.json",
            context_capacity=4096,
        )

        identity = adapter.identity()
        assert "model_hash" in identity
        assert "tokenizer_hash" in identity
        assert identity["kv_format"] == "llama.cpp"
        assert identity["context_capacity"] == 4096

    def test_lease_management(self):
        """Test lease acquisition and release."""
        pool = MockPool()
        adapter = ServerEngineAdapter(
            pool=pool,
            model_path="/nonexistent/model.gguf",
            tokenizer_path="/nonexistent/tokenizer.json",
            context_capacity=4096,
        )

        # First acquire should succeed
        assert adapter.acquire_lease() is True

        # Second acquire should fail
        assert adapter.acquire_lease() is False

        # Release and acquire again
        adapter.release_lease()
        assert adapter.acquire_lease() is True

    def test_generation(self):
        """Test generation through adapter."""
        pool = MockPool()
        adapter = ServerEngineAdapter(
            pool=pool,
            model_path="/nonexistent/model.gguf",
            tokenizer_path="/nonexistent/tokenizer.json",
            context_capacity=4096,
        )

        adapter.acquire_lease()

        result = adapter.generate(
            prompt_ids=[1, 2, 3],
            max_tokens=10,
            temperature=0.7,
            top_p=0.8,
            seed=42,
        )

        assert isinstance(result, GenerationResult)
        assert result.text == "Generated 5 tokens"
        assert result.finish_reason == "stop"
        assert result.n_tokens == 5
        assert result.n_cached == 3

        adapter.release_lease()

    def test_generation_without_lease(self):
        """Test that generation fails without lease."""
        pool = MockPool()
        adapter = ServerEngineAdapter(
            pool=pool,
            model_path="/nonexistent/model.gguf",
            tokenizer_path="/nonexistent/tokenizer.json",
            context_capacity=4096,
        )

        with pytest.raises(GenerationError, match="without lease"):
            adapter.generate(
                prompt_ids=[1, 2, 3],
                max_tokens=10,
                temperature=0.7,
                top_p=0.8,
                seed=42,
            )

    def test_generation_context_overflow(self):
        """Test that generation fails when prompt exceeds context."""
        pool = MockPool()
        adapter = ServerEngineAdapter(
            pool=pool,
            model_path="/nonexistent/model.gguf",
            tokenizer_path="/nonexistent/tokenizer.json",
            context_capacity=10,
        )

        adapter.acquire_lease()

        with pytest.raises(GenerationError, match="context is 10"):
            adapter.generate(
                prompt_ids=list(range(20)),  # 20 tokens > 10 context
                max_tokens=5,
                temperature=0.7,
                top_p=0.8,
                seed=42,
            )

        adapter.release_lease()

    def test_kv_boundary_tracking(self):
        """Test KV boundary advancement."""
        pool = MockPool()
        adapter = ServerEngineAdapter(
            pool=pool,
            model_path="/nonexistent/model.gguf",
            tokenizer_path="/nonexistent/tokenizer.json",
            context_capacity=4096,
        )

        assert adapter.kv_boundary() == 0

        adapter.acquire_lease()
        adapter.generate(
            prompt_ids=[1, 2, 3],
            max_tokens=10,
            temperature=0.7,
            top_p=0.8,
            seed=42,
        )
        adapter.release_lease()

        # Should be 3 (prompt) + 5 (generated) = 8
        assert adapter.kv_boundary() == 8

    def test_reset(self):
        """Test engine reset."""
        pool = MockPool()
        adapter = ServerEngineAdapter(
            pool=pool,
            model_path="/nonexistent/model.gguf",
            tokenizer_path="/nonexistent/tokenizer.json",
            context_capacity=4096,
        )

        adapter.acquire_lease()
        adapter.generate(
            prompt_ids=[1, 2, 3],
            max_tokens=10,
            temperature=0.7,
            top_p=0.8,
            seed=42,
        )
        adapter.release_lease()

        adapter.reset()

        assert adapter.kv_boundary() == 0
        assert adapter.acquire_lease() is True  # Lease should be released

    def test_coordinator_integration(self):
        """Test integration with SessionCoordinator."""
        pool = MockPool()
        adapter = ServerEngineAdapter(
            pool=pool,
            model_path="/nonexistent/model.gguf",
            tokenizer_path="/nonexistent/tokenizer.json",
            context_capacity=4096,
        )

        identity = SessionIdentity(
            session_id="test_session",
            schema_version="1.0",
            model_hash="test_model",
            tokenizer_hash="test_tokenizer",
            template_id="qwen3",
            system_instruction_hash="test_system",
            tool_registry_hash="test_tools",
            kv_format="llama.cpp",
            context_capacity=4096,
        )

        coordinator = SessionCoordinator(identity, adapter)
        coordinator.start()

        # Submit a user message
        from session.types import Revision

        coordinator.submit_user_message(
            text="Hello",
            expected_revision=Revision(0),
            idempotency_key="test_op_1",
        )

        # Wait for completion
        import time

        time.sleep(0.1)

        # Should have generated a response
        assert coordinator.revision.number >= 1
        assert len(coordinator.events) >= 1

    def test_generation_cancelled_before_start(self):
        """Pre-set cancel_event raises CancelledError before generation starts."""
        import threading

        from session.types import CancelledError

        pool = MockPool()
        adapter = ServerEngineAdapter(
            pool=pool,
            model_path="/nonexistent/model.gguf",
            tokenizer_path="/nonexistent/tokenizer.json",
            context_capacity=4096,
        )
        adapter.acquire_lease()

        cancel = threading.Event()
        cancel.set()
        with pytest.raises(CancelledError):
            adapter.generate(
                prompt_ids=[1, 2, 3],
                max_tokens=10,
                temperature=0.7,
                top_p=0.8,
                seed=42,
                cancel_event=cancel,
            )
        adapter.release_lease()

    def test_generation_cancelled_during_generation(self):
        """Cancel event set mid-generation raises CancelledError."""
        import threading

        from session.types import CancelledError

        class CancellingEngine(MockEngine):
            def __init__(self, max_seq=4096):
                super().__init__(max_seq)
                self._cancel = threading.Event()

            def generate(
                self,
                prompt_ids,
                max_tokens,
                temperature,
                top_p,
                seed,
                penalty,
                lp_mode,
                stops,
                chooser,
            ):
                yield ("P", len(prompt_ids))
                yield ("T", 1000, None)
                # Signal cancellation after first token
                self._cancel.set()
                yield ("T", 1001, None)

        pool = MockPool()
        engine = CancellingEngine()
        pool.engines = [engine]
        adapter = ServerEngineAdapter(
            pool=pool,
            model_path="/nonexistent/model.gguf",
            tokenizer_path="/nonexistent/tokenizer.json",
            context_capacity=4096,
        )
        adapter.acquire_lease()

        with pytest.raises(CancelledError):
            adapter.generate(
                prompt_ids=[1, 2, 3],
                max_tokens=10,
                temperature=0.7,
                top_p=0.8,
                seed=42,
                cancel_event=engine._cancel,
            )
        adapter.release_lease()

    def test_generation_wraps_unexpected_error(self):
        """Unexpected engine errors are wrapped in GenerationError."""
        pool = MockPool()

        class FailingEngine(MockEngine):
            def generate(
                self,
                prompt_ids,
                max_tokens,
                temperature,
                top_p,
                seed,
                penalty,
                lp_mode,
                stops,
                chooser,
            ):
                # Make this a generator function by yielding once
                yield ("P", 0)
                raise ValueError("engine exploded")

        pool.engines = [FailingEngine()]
        adapter = ServerEngineAdapter(
            pool=pool,
            model_path="/nonexistent/model.gguf",
            tokenizer_path="/nonexistent/tokenizer.json",
            context_capacity=4096,
        )
        adapter.acquire_lease()

        with pytest.raises(GenerationError, match="Generation failed"):
            adapter.generate(
                prompt_ids=[1, 2, 3],
                max_tokens=10,
                temperature=0.7,
                top_p=0.8,
                seed=42,
            )
        adapter.release_lease()

    def test_extract_tool_calls(self):
        """extract_tool_calls callback shapes the GenerationResult."""
        from session.types import ToolCall

        pool = MockPool()
        adapter = ServerEngineAdapter(
            pool=pool,
            model_path="/nonexistent/model.gguf",
            tokenizer_path="/nonexistent/tokenizer.json",
            context_capacity=4096,
            extract_tool_calls=lambda text: (
                "content",
                "reasoning text",
                [ToolCall(call_id="c1", name="lookup", arguments={}, declared_order=0)],
            ),
        )
        adapter.acquire_lease()

        result = adapter.generate(
            prompt_ids=[1, 2, 3],
            max_tokens=10,
            temperature=0.7,
            top_p=0.8,
            seed=42,
        )
        assert result.text == "content"
        assert result.reasoning == "reasoning text"
        assert result.finish_reason == "tool_calls"
        assert len(result.tool_calls) == 1
        adapter.release_lease()

    def test_save_load_kv_placeholders(self):
        """save_kv/load_kv are documented placeholders that do not raise."""
        pool = MockPool()
        adapter = ServerEngineAdapter(
            pool=pool,
            model_path="/nonexistent/model.gguf",
            tokenizer_path="/nonexistent/tokenizer.json",
            context_capacity=4096,
        )
        adapter.save_kv("/tmp/test.kv")
        adapter.load_kv("/tmp/test.kv")
