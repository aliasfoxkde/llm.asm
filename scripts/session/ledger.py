"""Event/transcript ledger: append-only event storage and reconstruction."""

from __future__ import annotations

import time
from typing import Any, Optional

from .types import Event, EventKind, Revision


class EventLedger:
    """Append-only event ledger with reconstruction support.

    Events are immutable and ordered by sequence number. The ledger supports:
    - Appending new events
    - Reconstructing the transcript up to a revision
    - Computing content hashes for integrity
    """

    def __init__(self):
        self._events: list[Event] = []
        self._by_id: dict[str, Event] = {}

    def append(
        self,
        kind: EventKind,
        content: dict[str, Any],
        parent_revision: Revision,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Event:
        """Append a new event to the ledger."""
        sequence = len(self._events)
        event_id = Event.new_id()
        content_hash = Event.compute_hash(kind, content)

        event = Event(
            event_id=event_id,
            kind=kind,
            sequence=sequence,
            parent_revision=parent_revision,
            content=content,
            content_hash=content_hash,
            timestamp=time.time(),
            metadata=metadata or {},
        )

        self._events.append(event)
        self._by_id[event_id] = event
        return event

    def get(self, event_id: str) -> Optional[Event]:
        """Get an event by ID."""
        return self._by_id.get(event_id)

    def get_range(self, start: int, end: int) -> list[Event]:
        """Get events in sequence range [start, end)."""
        return self._events[start:end]

    def up_to_revision(self, revision: Revision) -> list[Event]:
        """Get all events up to and including the given revision."""
        result = []
        for event in self._events:
            if event.sequence <= revision.number:
                result.append(event)
            else:
                break
        return result

    def all_events(self) -> list[Event]:
        """Get all events in order."""
        return list(self._events)

    def last_event(self) -> Optional[Event]:
        """Get the most recent event."""
        return self._events[-1] if self._events else None

    def __len__(self) -> int:
        return len(self._events)

    def reconstruct_messages(self, up_to: Optional[Revision] = None) -> list[dict[str, Any]]:
        """Reconstruct the message list for prompt rendering.

        Returns a list of messages in the format expected by the chat template:
        [{"role": "user"|"assistant"|"tool", "content": ..., ...}, ...]
        """
        events = self.all_events()
        if up_to:
            events = [e for e in events if e.sequence <= up_to.number]

        messages = []
        for event in events:
            if event.kind == EventKind.USER_MESSAGE:
                messages.append(
                    {
                        "role": "user",
                        "content": event.content.get("text", ""),
                    }
                )
            elif event.kind == EventKind.ASSISTANT_MESSAGE:
                msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": event.content.get("text", ""),
                }
                if "tool_calls" in event.content:
                    msg["tool_calls"] = event.content["tool_calls"]
                messages.append(msg)
            elif event.kind == EventKind.TOOL_RESULT:
                # Two payload shapes exist: a single result ({call_id, output, ...})
                # and a committed batch ({"results": [{call_id, output, ...}, ...]}).
                results = event.content.get("results")
                if results is not None:
                    for r in results:
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": r.get("call_id"),
                                "content": str(r.get("output", "")),
                            }
                        )
                else:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": event.content.get("call_id"),
                            "content": str(event.content.get("output", "")),
                        }
                    )
            # COMPACTION and SYSTEM events are not included in message reconstruction
        return messages

    def verify_integrity(self) -> list[str]:
        """Verify event integrity. Returns list of errors."""
        errors = []
        for i, event in enumerate(self._events):
            if event.sequence != i:
                errors.append(f"Event {event.event_id}: sequence mismatch {event.sequence} != {i}")
            expected_hash = Event.compute_hash(event.kind, event.content)
            if event.content_hash != expected_hash:
                errors.append(f"Event {event.event_id}: content hash mismatch")
        return errors
