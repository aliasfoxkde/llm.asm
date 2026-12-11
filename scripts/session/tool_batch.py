"""Tool-batch transaction coordination for atomic tool-result commits.

This module implements:
- Pending tool-call tracking
- Atomic tool-result batch append
- Partial/failure semantics
- Exactly-one continuation per batch
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from .types import (
    InvalidStateError,
    ToolCall,
    ToolResult,
)


@dataclass
class PendingToolCall:
    """A tool call awaiting its result."""
    call_id: str
    name: str
    arguments: dict[str, Any]
    declared_order: int
    timestamp: float = field(default_factory=time.time)

    @staticmethod
    def from_tool_call(tc: ToolCall, order: int) -> "PendingToolCall":
        return PendingToolCall(
            call_id=tc.call_id,
            name=tc.name,
            arguments=tc.arguments,
            declared_order=order,
        )


@dataclass
class ToolBatchTransaction:
    """An in-progress tool-batch transaction.

    Tracks pending calls and collected results.
    Commits atomically when all results are in.
    """
    batch_id: str
    assistant_message_id: str
    pending_calls: list[PendingToolCall]
    collected_results: dict[str, ToolResult] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    @staticmethod
    def new_id() -> str:
        import uuid
        return "batch_" + uuid.uuid4().hex[:16]

    @property
    def is_complete(self) -> bool:
        """Check if all pending calls have results."""
        return len(self.collected_results) == len(self.pending_calls)

    @property
    def missing_calls(self) -> list[str]:
        """Get call IDs that are still missing results."""
        pending_ids = {pc.call_id for pc in self.pending_calls}
        return list(pending_ids - set(self.collected_results.keys()))

    def add_result(self, result: ToolResult) -> None:
        """Add a tool result to the batch.

        Raises:
            InvalidStateError: If call_id is not in pending calls.
        """
        valid_ids = {pc.call_id for pc in self.pending_calls}
        if result.call_id not in valid_ids:
            raise InvalidStateError(
                f"Unknown call_id: {result.call_id}"
            )
        if result.call_id in self.collected_results:
            raise InvalidStateError(
                f"Duplicate result for call_id: {result.call_id}"
            )
        self.collected_results[result.call_id] = result

    def get_ordered_results(self) -> list[ToolResult]:
        """Get results in the original declared call order."""
        order_map = {pc.call_id: pc.declared_order for pc in self.pending_calls}
        sorted_ids = sorted(
            self.collected_results.keys(),
            key=lambda cid: order_map.get(cid, 999),
        )
        return [self.collected_results[cid] for cid in sorted_ids]

    def export_state(self) -> dict[str, Any]:
        """Export for checkpointing."""
        return {
            "batch_id": self.batch_id,
            "assistant_message_id": self.assistant_message_id,
            "pending_calls": [
                {
                    "call_id": pc.call_id,
                    "name": pc.name,
                    "arguments": pc.arguments,
                    "declared_order": pc.declared_order,
                }
                for pc in self.pending_calls
            ],
            "collected_results": {
                cid: {
                    "call_id": r.call_id,
                    "output": r.output,
                    "is_error": r.is_error,
                }
                for cid, r in self.collected_results.items()
            },
        }


class ToolBatchManager:
    """Manages tool-batch transactions for a session.

    Ensures:
    - Only valid outstanding calls can receive results
    - Results are serialized in declared order
    - Batch commits atomically
    - Exactly one continuation per batch
    """

    def __init__(self):
        self._active_batch: Optional[ToolBatchTransaction] = None
        self._completed_batches: list[ToolBatchTransaction] = []

    @property
    def active_batch(self) -> Optional[ToolBatchTransaction]:
        return self._active_batch

    @property
    def has_active_batch(self) -> bool:
        return self._active_batch is not None

    def begin_batch(
        self,
        assistant_message_id: str,
        tool_calls: list[ToolCall],
    ) -> ToolBatchTransaction:
        """Begin a new tool-batch transaction.

        Raises:
            InvalidStateError: If there's already an active batch.
        """
        if self._active_batch is not None:
            raise InvalidStateError(
                "Cannot begin new batch while one is active"
            )

        pending = [
            PendingToolCall.from_tool_call(tc, i)
            for i, tc in enumerate(tool_calls)
        ]

        self._active_batch = ToolBatchTransaction(
            batch_id=ToolBatchTransaction.new_id(),
            assistant_message_id=assistant_message_id,
            pending_calls=pending,
        )
        return self._active_batch

    def add_result(self, result: ToolResult) -> None:
        """Add a tool result to the active batch.

        Raises:
            InvalidStateError: If no active batch or invalid call_id.
        """
        if self._active_batch is None:
            raise InvalidStateError("No active tool batch")
        self._active_batch.add_result(result)

    def commit_batch(self) -> list[ToolResult]:
        """Commit the active batch if complete.

        Returns the ordered results.
        Raises:
            InvalidStateError: If batch is not complete.
        """
        if self._active_batch is None:
            raise InvalidStateError("No active tool batch")
        if not self._active_batch.is_complete:
            missing = self._active_batch.missing_calls
            raise InvalidStateError(
                f"Batch incomplete, missing results for: {missing}"
            )

        results = self._active_batch.get_ordered_results()
        self._completed_batches.append(self._active_batch)
        self._active_batch = None
        return results

    def peek_batch(self) -> Optional[ToolBatchTransaction]:
        """Return the active batch without consuming it."""
        return self._active_batch

    def restore_batch(self, batch: Optional[ToolBatchTransaction]) -> None:
        """Restore a batch after a rejected commit."""
        self._active_batch = batch

    def cancel_batch(self) -> None:
        """Cancel the active batch without committing."""
        self._active_batch = None

    def get_missing_calls(self) -> list[str]:
        """Get call IDs missing results in the active batch."""
        if self._active_batch is None:
            return []
        return self._active_batch.missing_calls

    def export_state(self) -> dict[str, Any]:
        """Export for checkpointing."""
        return {
            "active_batch": self._active_batch.export_state() if self._active_batch else None,
            "completed_count": len(self._completed_batches),
        }