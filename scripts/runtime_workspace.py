#!/usr/bin/env python3
"""Reusable runtime workspace contract for bounded scratch allocation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self  # type: ignore[attr-defined]


@dataclass(frozen=True)
class WorkspaceSpec:
    """Specification for workspace sizing."""

    max_sequence_length: int
    max_batch_size: int
    hidden_size: int
    num_layers: int


class RuntimeWorkspace:
    """Reusable runtime workspace with bounded scratch allocation."""

    def __init__(self, spec: WorkspaceSpec):
        if spec.max_sequence_length <= 0:
            raise ValueError("max_sequence_length must be positive")
        if spec.max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")
        if spec.hidden_size <= 0:
            raise ValueError("hidden_size must be positive")
        if spec.num_layers <= 0:
            raise ValueError("num_layers must be positive")

        self.spec = spec
        self._scratch: dict[str, bytearray] = {}
        self._allocated = False
        self._closed = False

    @classmethod
    def create(cls, spec: WorkspaceSpec) -> Self:
        """Create a workspace with the given specification."""
        workspace = cls(spec)
        workspace._allocate_scratch()
        workspace._allocated = True
        return workspace

    def _allocate_scratch(self) -> None:
        """Allocate bounded scratch buffers from model and batch metadata."""
        # Compute bounded sizes from spec
        sequence_bytes = self.spec.max_sequence_length * self.spec.hidden_size * 4  # float32
        batch_bytes = self.spec.max_batch_size * self.spec.hidden_size * 4
        layer_bytes = sequence_bytes * self.spec.num_layers

        # Check for overflow
        if sequence_bytes > 2**31 - 1:
            raise ValueError("sequence scratch size overflow")
        if batch_bytes > 2**31 - 1:
            raise ValueError("batch scratch size overflow")
        if layer_bytes > 2**31 - 1:
            raise ValueError("layer scratch size overflow")

        # Allocate bounded scratch buffers
        self._scratch["sequence"] = bytearray(sequence_bytes)
        self._scratch["batch"] = bytearray(batch_bytes)
        self._scratch["layer"] = bytearray(layer_bytes)

    def get_scratch(self, name: str) -> bytearray:
        """Get a scratch buffer by name."""
        if self._closed:
            raise ValueError("workspace is closed")
        if not self._allocated:
            raise ValueError("workspace is not allocated")
        if name not in self._scratch:
            raise ValueError(f"unknown scratch buffer: {name}")
        return self._scratch[name]

    def reset(self) -> None:
        """Reset all scratch buffers to zero."""
        if self._closed:
            raise ValueError("workspace is closed")
        if not self._allocated:
            raise ValueError("workspace is not allocated")

        for buffer in self._scratch.values():
            buffer[:] = b"\x00" * len(buffer)

    def close(self) -> None:
        """Close the workspace and release resources."""
        if not self._closed:
            self._scratch.clear()
            self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
