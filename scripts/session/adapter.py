"""Runtime adapter protocol and fake implementation for testing."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any

from .types import (
    CancelledError,
    GenerationError,
    GenerationResult,
)


class SessionEngineAdapter(ABC):
    """Protocol for the inference engine adapter.

    The adapter owns the model process and KV state. The session coordinator
    acquires an exclusive lease before generation and releases it after.
    """

    @abstractmethod
    def identity(self) -> dict[str, Any]:
        """Return engine identity: model_hash, tokenizer_hash, kv_format, context_capacity."""
        pass

    @abstractmethod
    def acquire_lease(self) -> bool:
        """Acquire exclusive generation lease. Returns True if acquired."""
        pass

    @abstractmethod
    def release_lease(self) -> None:
        """Release the generation lease."""
        pass

    @abstractmethod
    def generate(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        stop: list[str] | None = None,
        cancel_event: Any | None = None,
    ) -> GenerationResult:
        """Generate a response. Raises GenerationError on failure, CancelledError on cancel."""
        pass

    @abstractmethod
    def kv_boundary(self) -> int:
        """Return the current KV cache boundary (number of tokens with valid KV)."""
        pass

    @abstractmethod
    def reset(self) -> None:
        """Reset engine to known-good state (clears KV cache)."""
        pass

    @abstractmethod
    def save_kv(self, path: str) -> None:
        """Save KV snapshot to path."""
        pass

    @abstractmethod
    def load_kv(self, path: str) -> None:
        """Load KV snapshot from path."""
        pass


class FakeEngineAdapter(SessionEngineAdapter):
    """Fake engine for deterministic testing.

    Simulates:
    - Successful generation with configurable output
    - Generation failure
    - Interrupted generation
    - Cancellation
    - KV state advancement
    - Checkpoint/restore
    """

    def __init__(
        self,
        model_hash: str = "fake_model",
        tokenizer_hash: str = "fake_tokenizer",
        kv_format: str = "fake_kv",
        context_capacity: int = 4096,
    ):
        """Initialize the fake engine adapter.

        Args:
            model_hash: Hash identifier for the model
            tokenizer_hash: Hash identifier for the tokenizer
            kv_format: Format identifier for KV cache
            context_capacity: Maximum context length in tokens
        """
        self._model_hash = model_hash
        self._tokenizer_hash = tokenizer_hash
        self._kv_format = kv_format
        self._context_capacity = context_capacity
        self._lease_held = False
        self._kv_boundary = 0
        self._generation_count = 0
        self._reset_count = 0
        self._save_count = 0
        self._load_count = 0

        # Configurable behavior
        self._next_result: GenerationResult | None = None
        self._next_error: Exception | None = None
        self._generation_delay: float = 0.0

    def identity(self) -> dict[str, Any]:
        """Return the engine identity information.

        Returns:
            Dictionary containing model, tokenizer, KV format, and context capacity
        """
        return {
            "model_hash": self._model_hash,
            "tokenizer_hash": self._tokenizer_hash,
            "kv_format": self._kv_format,
            "context_capacity": self._context_capacity,
        }

    def acquire_lease(self) -> bool:
        """Acquire exclusive generation lease.

        Returns:
            True if lease was acquired, False if already held
        """
        if self._lease_held:
            return False
        self._lease_held = True
        return True

    def release_lease(self) -> None:
        self._lease_held = False

    def generate(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        stop: list[str] | None = None,
        cancel_event: Any | None = None,
    ) -> GenerationResult:
        if not self._lease_held:
            raise GenerationError("Generation attempted without lease")

        self._generation_count += 1

        if self._generation_delay > 0:
            time.sleep(self._generation_delay)

        if cancel_event and cancel_event.is_set():
            raise CancelledError("Generation cancelled")

        if self._next_error:
            err = self._next_error
            self._next_error = None
            raise err

        if self._next_result:
            result = self._next_result
            self._next_result = None
        else:
            # Default: generate some tokens
            n_tokens = min(max_tokens, 10)
            result = GenerationResult(
                text=f"Generated response {self._generation_count}",
                finish_reason="stop",
                n_tokens=n_tokens,
                n_cached=min(len(prompt_ids), self._kv_boundary),
            )

        # Advance KV boundary
        self._kv_boundary += len(prompt_ids) + result.n_tokens
        return result

    def kv_boundary(self) -> int:
        return self._kv_boundary

    def reset(self) -> None:
        self._reset_count += 1
        self._kv_boundary = 0
        self._lease_held = False

    def save_kv(self, path: str) -> None:
        self._save_count += 1
        # Fake: just record the save

    def load_kv(self, path: str) -> None:
        self._load_count += 1
        # Fake: just record the load

    # Test helpers

    def set_next_result(self, result: GenerationResult) -> None:
        """Configure the next generation to return this result."""
        self._next_result = result

    def set_next_error(self, error: Exception) -> None:
        """Configure the next generation to raise this error."""
        self._next_error = error

    def set_generation_delay(self, seconds: float) -> None:
        """Add delay to generation (for testing cancellation)."""
        self._generation_delay = seconds

    @property
    def generation_count(self) -> int:
        return self._generation_count

    @property
    def reset_count(self) -> int:
        return self._reset_count

    @property
    def save_count(self) -> int:
        return self._save_count

    @property
    def load_count(self) -> int:
        return self._load_count

    @property
    def lease_held(self) -> bool:
        return self._lease_held
