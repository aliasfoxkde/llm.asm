"""Transaction support: commit/rollback and idempotency handling."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from .types import (
    IdempotencyConflictError,
    Operation,
    OperationStatus,
    Revision,
)


@dataclass
class IdempotencyRecord:
    """Record of a completed or in-flight operation for idempotency."""

    idempotency_key: str
    payload_hash: str
    operation_id: str
    status: OperationStatus
    payload: Optional[dict[str, Any]] = None
    result: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    completed_at: Optional[float] = None


class TransactionManager:
    """Manages idempotency and transaction state.

    Tracks operations by idempotency key to support:
    - Duplicate request detection
    - Payload conflict detection
    - Result caching for retries
    """

    def __init__(self, max_records: int = 1000):
        self._lock = threading.RLock()
        self._records: dict[str, IdempotencyRecord] = {}
        self._max_records = max_records

    def check_idempotency(
        self,
        idempotency_key: str,
        payload: dict[str, Any],
    ) -> Optional[IdempotencyRecord]:
        """Check if this idempotency key has been seen before.

        Returns the existing record if found, None otherwise.
        Raises IdempotencyConflictError if key exists with different payload.
        """
        with self._lock:
            record = self._records.get(idempotency_key)
            if record is None:
                return None

            payload_hash = Operation.compute_payload_hash(payload)
            if record.payload_hash != payload_hash:
                raise IdempotencyConflictError(
                    f"Idempotency key {idempotency_key} reused with different payload"
                )
            return record

    def begin_operation(
        self,
        operation: Operation,
    ) -> IdempotencyRecord:
        """Register a new operation for idempotency tracking."""
        with self._lock:
            payload_hash = Operation.compute_payload_hash(operation.payload)
            record = IdempotencyRecord(
                idempotency_key=operation.idempotency_key,
                payload_hash=payload_hash,
                operation_id=operation.operation_id,
                status=OperationStatus.QUEUED,
                payload=operation.payload,
            )
            self._records[operation.idempotency_key] = record
            self._evict_old_records()
            return record

    def update_operation(
        self,
        idempotency_key: str,
        status: OperationStatus,
        result: Optional[dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> None:
        """Update the status of an operation."""
        with self._lock:
            record = self._records.get(idempotency_key)
            if record:
                record.status = status
                record.result = result
                record.error = error
                if status in (
                    OperationStatus.COMPLETED,
                    OperationStatus.FAILED,
                    OperationStatus.CANCELLED,
                ):
                    record.completed_at = time.time()

    def get_record(self, idempotency_key: str) -> Optional[IdempotencyRecord]:
        """Get the record for an idempotency key."""
        with self._lock:
            return self._records.get(idempotency_key)

    def _evict_old_records(self) -> None:
        """Evict oldest records if over capacity."""
        if len(self._records) <= self._max_records:
            return

        # Sort by created_at and remove oldest
        sorted_keys = sorted(
            self._records.keys(),
            key=lambda k: self._records[k].created_at,
        )
        to_remove = len(self._records) - self._max_records
        for key in sorted_keys[:to_remove]:
            del self._records[key]

    def clear(self) -> None:
        """Clear all records."""
        with self._lock:
            self._records.clear()


@dataclass
class Transaction:
    """A transaction that groups multiple mutations.

    Transactions are committed atomically: either all mutations apply or none do.
    """

    transaction_id: str
    session_id: str
    expected_revision: Revision
    mutations: list[dict[str, Any]] = field(default_factory=list)
    committed: bool = False
    created_at: float = field(default_factory=time.time)

    @staticmethod
    def new_id() -> str:
        import uuid

        return "txn_" + uuid.uuid4().hex[:16]

    def add_mutation(self, mutation: dict[str, Any]) -> None:
        """Add a mutation to this transaction."""
        if self.committed:
            raise RuntimeError("Cannot add mutation to committed transaction")
        self.mutations.append(mutation)

    def commit(self) -> None:
        """Mark transaction as committed."""
        self.committed = True

    def rollback(self) -> None:
        """Mark transaction as rolled back (clear mutations)."""
        self.mutations.clear()
        self.committed = False
