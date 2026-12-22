"""Tests for session ledger module."""

from __future__ import annotations

from session.ledger import EventLedger
from session.types import Event, EventKind, Revision


def test_event_ledger_initialization() -> None:
    """EventLedger initializes empty."""
    ledger = EventLedger()
    assert len(ledger) == 0
    assert ledger.last_event() is None


def test_event_ledger_append() -> None:
    """EventLedger.append() adds events."""
    ledger = EventLedger()
    event = ledger.append(
        kind=EventKind.USER_MESSAGE,
        content={"text": "test message"},
        parent_revision=Revision(number=0),
    )
    assert isinstance(event, Event)
    assert len(ledger) == 1
    assert ledger.last_event() == event


def test_event_ledger_get() -> None:
    """EventLedger.get() retrieves events by ID."""
    ledger = EventLedger()
    event = ledger.append(
        kind=EventKind.USER_MESSAGE,
        content={"text": "test message"},
        parent_revision=Revision(number=0),
    )
    retrieved = ledger.get(event.event_id)
    assert retrieved == event


def test_event_ledger_get_range() -> None:
    """EventLedger.get_range() retrieves events in sequence range."""
    ledger = EventLedger()
    for i in range(5):
        ledger.append(
            kind=EventKind.USER_MESSAGE,
            content={"text": f"message {i}"},
            parent_revision=Revision(number=i),
        )
    events = ledger.get_range(1, 3)
    assert len(events) == 2
    assert events[0].sequence == 1
    assert events[1].sequence == 2


def test_event_ledger_up_to_revision() -> None:
    """EventLedger.up_to_revision() retrieves events up to revision."""
    ledger = EventLedger()
    for i in range(5):
        ledger.append(
            kind=EventKind.USER_MESSAGE,
            content={"text": f"message {i}"},
            parent_revision=Revision(number=i),
        )
    events = ledger.up_to_revision(Revision(number=2))
    assert len(events) == 3
    assert events[-1].sequence == 2


def test_event_ledger_all_events() -> None:
    """EventLedger.all_events() retrieves all events."""
    ledger = EventLedger()
    for i in range(3):
        ledger.append(
            kind=EventKind.USER_MESSAGE,
            content={"text": f"message {i}"},
            parent_revision=Revision(number=i),
        )
    events = ledger.all_events()
    assert len(events) == 3


def test_event_ledger_reconstruct_messages() -> None:
    """EventLedger.reconstruct_messages() reconstructs message list."""
    ledger = EventLedger()
    ledger.append(
        kind=EventKind.USER_MESSAGE,
        content={"text": "hello"},
        parent_revision=Revision(number=0),
    )
    ledger.append(
        kind=EventKind.ASSISTANT_MESSAGE,
        content={"text": "hi there"},
        parent_revision=Revision(number=1),
    )
    messages = ledger.reconstruct_messages()
    assert len(messages) == 2
    assert messages[0]["role"] == "user"
    assert messages[1]["role"] == "assistant"


def test_event_ledger_verify_integrity() -> None:
    """EventLedger.verify_integrity() checks event integrity."""
    ledger = EventLedger()
    ledger.append(
        kind=EventKind.USER_MESSAGE,
        content={"text": "test message"},
        parent_revision=Revision(number=0),
    )
    errors = ledger.verify_integrity()
    assert len(errors) == 0
