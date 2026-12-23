"""Tests for session transactions module."""

from __future__ import annotations

from session.transactions import (
    IdempotencyRecord,
    Transaction,
    TransactionManager,
)
from session.types import EventKind, OperationStatus, Revision


def test_idempotency_record_initialization() -> None:
    """IdempotencyRecord initializes with expected fields."""
    record = IdempotencyRecord(
        idempotency_key="key-123",
        payload_hash="hash-456",
        operation_id="op-789",
        status=OperationStatus.PENDING,
    )
    assert record.idempotency_key == "key-123"
    assert record.payload_hash == "hash-456"
    assert record.operation_id == "op-789"
    assert record.status == OperationStatus.PENDING


def test_transaction_manager_initialization() -> None:
    """TransactionManager initializes with default capacity."""
    manager = TransactionManager()
    assert manager._max_records == 1000


def test_transaction_manager_check_idempotency() -> None:
    """TransactionManager.check_idempotency() checks for existing records."""
    manager = TransactionManager()
    result = manager.check_idempotency("key-123", {"data": "hash-456"})
    assert result is None


def test_transaction_manager_begin_operation() -> None:
    """TransactionManager.begin_operation() registers new operation."""
    from session.types import Operation

    manager = TransactionManager()
    operation = Operation(
        operation_id="op-789",
        session_id="session-123",
        idempotency_key="key-123",
        expected_revision=Revision(number=0),
        kind=EventKind.USER_MESSAGE,
        payload={"data": "test"},
    )
    record = manager.begin_operation(operation)
    assert isinstance(record, IdempotencyRecord)
    assert record.idempotency_key == "key-123"
    assert record.status == OperationStatus.QUEUED


def test_transaction_manager_update_operation() -> None:
    """TransactionManager.update_operation() updates operation status."""
    from session.types import Operation

    manager = TransactionManager()
    operation = Operation(
        operation_id="op-789",
        session_id="session-123",
        idempotency_key="key-123",
        expected_revision=Revision(number=0),
        kind=EventKind.USER_MESSAGE,
        payload={"data": "test"},
    )
    manager.begin_operation(operation)
    manager.update_operation("key-123", OperationStatus.COMPLETED)
    record = manager.get_record("key-123")
    assert record is not None
    assert record.status == OperationStatus.COMPLETED
    assert record.completed_at is not None


def test_transaction_manager_get_record() -> None:
    """TransactionManager.get_record() retrieves records."""
    from session.types import Operation

    manager = TransactionManager()
    operation = Operation(
        operation_id="op-789",
        session_id="session-123",
        idempotency_key="key-123",
        expected_revision=Revision(number=0),
        kind=EventKind.USER_MESSAGE,
        payload={"data": "test"},
    )
    manager.begin_operation(operation)
    record = manager.get_record("key-123")
    assert record is not None
    assert record.idempotency_key == "key-123"


def test_transaction_manager_clear() -> None:
    """TransactionManager.clear() removes all records."""
    from session.types import Operation

    manager = TransactionManager()
    operation = Operation(
        operation_id="op-789",
        session_id="session-123",
        idempotency_key="key-123",
        expected_revision=Revision(number=0),
        kind=EventKind.USER_MESSAGE,
        payload={"data": "test"},
    )
    manager.begin_operation(operation)
    manager.clear()
    record = manager.get_record("key-123")
    assert record is None


def test_transaction_initialization() -> None:
    """Transaction initializes with expected fields."""
    tx = Transaction(
        transaction_id="tx-123",
        session_id="session-456",
        expected_revision=Revision(number=1),
    )
    assert tx.transaction_id == "tx-123"
    assert tx.session_id == "session-456"
    assert not tx.committed


def test_transaction_add_mutation() -> None:
    """Transaction.add_mutation() adds mutations."""
    tx = Transaction(
        transaction_id="tx-123",
        session_id="session-456",
        expected_revision=Revision(number=1),
    )
    tx.add_mutation({"mutation_id": "mutation-1", "data": "test"})
    assert len(tx.mutations) == 1


def test_transaction_commit() -> None:
    """Transaction.commit() marks transaction as committed."""
    tx = Transaction(
        transaction_id="tx-123",
        session_id="session-456",
        expected_revision=Revision(number=1),
    )
    tx.add_mutation({"mutation_id": "mutation-1", "data": "test"})
    tx.commit()
    assert tx.committed


def test_transaction_rollback() -> None:
    """Transaction.rollback() clears mutations."""
    tx = Transaction(
        transaction_id="tx-123",
        session_id="session-456",
        expected_revision=Revision(number=1),
    )
    tx.add_mutation({"mutation_id": "mutation-1", "data": "test"})
    tx.rollback()
    assert len(tx.mutations) == 0
    assert not tx.committed
