"""Thin adapter connecting SessionEngineAdapter protocol to existing server.py Engine/Pool.

This adapter does not duplicate the model runtime. It delegates to the existing
Engine and Pool infrastructure from scripts/server.py, providing the session
coordinator with the SessionEngineAdapter interface.
"""
from __future__ import annotations

import hashlib
import os
import threading
from typing import Any, Optional

from .adapter import SessionEngineAdapter
from .types import CancelledError, GenerationError, GenerationResult


class ServerEngineAdapter(SessionEngineAdapter):
    """Adapter that connects the session coordinator to the existing server.py Engine/Pool.

    This adapter:
    - Uses the existing Pool to acquire/release engines
    - Delegates generation to Engine.generate()
    - Tracks KV boundary from engine responses
    - Provides lease management for exclusive session access
    """

    def __init__(
        self,
        pool,
        model_path: str,
        tokenizer_path: str,
        context_capacity: int,
    ):
        """Initialize adapter with existing Pool and model/tokenizer paths.

        Args:
            pool: Existing Pool instance from server.py
            model_path: Path to model file (for hashing)
            tokenizer_path: Path to tokenizer file (for hashing)
            context_capacity: Maximum context tokens
        """
        self._pool = pool
        self._model_path = model_path
        self._tokenizer_path = tokenizer_path
        self._context_capacity = context_capacity

        # Compute identity hashes
        self._model_hash = self._compute_file_hash(model_path)
        self._tokenizer_hash = self._compute_file_hash(tokenizer_path)

        # Lease management
        self._lease_lock = threading.Lock()
        self._lease_held = False

        # KV boundary tracking
        self._kv_boundary = 0
        self._kv_lock = threading.Lock()

    def _compute_file_hash(self, path: str) -> str:
        """Compute SHA256 hash of file (first 16 chars)."""
        if not os.path.exists(path):
            return "unknown"
        hasher = hashlib.sha256()
        with open(path, "rb") as f:
            # Read in chunks to handle large files
            for chunk in iter(lambda: f.read(65536), b""):
                hasher.update(chunk)
        return hasher.hexdigest()[:16]

    def identity(self) -> dict[str, Any]:
        """Return engine identity."""
        return {
            "model_hash": self._model_hash,
            "tokenizer_hash": self._tokenizer_hash,
            "kv_format": "llama.cpp",
            "context_capacity": self._context_capacity,
        }

    def acquire_lease(self) -> bool:
        """Acquire exclusive generation lease."""
        with self._lease_lock:
            if self._lease_held:
                return False
            self._lease_held = True
            return True

    def release_lease(self) -> None:
        """Release the generation lease."""
        with self._lease_lock:
            self._lease_held = False

    def generate(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        stop: Optional[list[str]] = None,
        cancel_event: Optional[Any] = None,
    ) -> GenerationResult:
        """Generate a response using the existing Engine.

        Args:
            prompt_ids: Token IDs for the prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling parameter
            seed: Random seed
            stop: Optional stop sequences
            cancel_event: Optional threading.Event for cancellation

        Returns:
            GenerationResult with text, finish_reason, token counts

        Raises:
            GenerationError: If generation fails
            CancelledError: If generation is cancelled
        """
        if not self._lease_held:
            raise GenerationError("Generation attempted without lease")

        if len(prompt_ids) >= self._context_capacity:
            raise GenerationError(
                f"Prompt has {len(prompt_ids)} tokens; context is {self._context_capacity}"
            )

        try:
            # Acquire engine from pool (this blocks until available)
            engine = self._pool.acquire(prompt_ids)

            try:
                # Check for cancellation before starting
                if cancel_event and cancel_event.is_set():
                    raise CancelledError("Generation cancelled before start")

                # Generate using existing Engine.generate()
                # The engine yields events: ("P", n_cached), ("T", token_id, logprobs), ("D", reason, ...)
                out_ids = []
                n_cached = 0
                finish_reason = "length"

                for event in engine.generate(
                    prompt_ids,
                    max_tokens,
                    temperature,
                    top_p,
                    seed,
                    1.0,  # repetition_penalty
                    0,    # lp_mode (no logprobs)
                    stop or [],
                    None,  # chooser (no constrained decoding)
                ):
                    # Check for cancellation during generation
                    if cancel_event and cancel_event.is_set():
                        raise CancelledError("Generation cancelled during generation")

                    if event[0] == "P":
                        # Prefill event: ("P", n_cached)
                        n_cached = event[1]
                    elif event[0] == "T":
                        # Token event: ("T", token_id, logprobs)
                        out_ids.append(event[1])
                    elif event[0] == "D":
                        # Done event: ("D", reason, n_gen, prefill_us, decode_us)
                        reason = event[1]
                        finish_reason = {
                            "eos": "stop",
                            "stop": "stop",
                            "length": "length",
                            "ctx": "length",
                        }.get(reason, "length")

                # Decode output tokens
                text = engine.tok.decode(out_ids, skip_special_tokens=True)

                # Update KV boundary
                with self._kv_lock:
                    self._kv_boundary += len(prompt_ids) + len(out_ids)

                return GenerationResult(
                    text=text,
                    finish_reason=finish_reason,
                    n_tokens=len(out_ids),
                    n_cached=n_cached,
                )

            finally:
                # Always release engine back to pool
                self._pool.release(engine)

        except Exception as e:
            if isinstance(e, (CancelledError, GenerationError)):
                raise
            raise GenerationError(f"Generation failed: {e}") from e

    def kv_boundary(self) -> int:
        """Return the current KV cache boundary."""
        with self._kv_lock:
            return self._kv_boundary

    def reset(self) -> None:
        """Reset engine to known-good state (clears KV cache).

        This releases all engines in the pool and resets the KV boundary.
        """
        # Reset KV boundary
        with self._kv_lock:
            self._kv_boundary = 0

        # Release lease
        with self._lease_lock:
            self._lease_held = False

        # Note: We don't actually clear the engine's KV cache here because
        # the Pool manages engine lifecycle. The engines will be reused
        # for the next session, and the session coordinator will handle
        # KV state through the checkpoint/restore mechanism.

    def save_kv(self, path: str) -> None:
        """Save KV snapshot to path.

        Note: The existing server.py Engine doesn't expose KV snapshot APIs.
        This is a placeholder for future engine protocol extensions.
        For now, we rely on the session checkpoint mechanism to save
        the transcript and manifest, and the engine will rebuild KV
        from the transcript on restore.
        """
        # Placeholder: KV snapshot not yet implemented in engine protocol
        pass

    def load_kv(self, path: str) -> None:
        """Load KV snapshot from path.

        Note: The existing server.py Engine doesn't expose KV snapshot APIs.
        This is a placeholder for future engine protocol extensions.
        For now, we rely on the session checkpoint mechanism to restore
        the transcript and manifest, and the engine will rebuild KV
        from the transcript on restore.
        """
        # Placeholder: KV snapshot not yet implemented in engine protocol
        pass