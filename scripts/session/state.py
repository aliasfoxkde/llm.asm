"""Session state machine: canonical session state and allowed transitions."""
from __future__ import annotations

import threading
import time
from typing import Optional

from .types import (
    Event,
    EventKind,
    InvalidStateError,
    Revision,
    SessionIdentity,
    SessionSnapshot,
    SessionState,
    ToolBatch,
)


class SessionState_:
    """Canonical session state with thread-safe transitions.

    Enforces the state machine defined in the session contract:
    - CREATED -> READY after identity validation
    - READY -> QUEUED when mutation accepted
    - QUEUED -> GENERATING when lease acquired
    - GENERATING -> AWAITING_TOOLS when tool calls present
    - AWAITING_TOOLS -> QUEUED when tool batch committed
    - GENERATING -> READY when normal turn commits
    - READY -> CHECKPOINTING -> READY for save
    - READY -> RESTORING -> READY for restore
    - Any -> FAILED for invariant violation
    - READY -> CLOSED after explicit close
    """

    _ALLOWED_TRANSITIONS: dict[SessionState, set[SessionState]] = {
        SessionState.CREATED: {SessionState.READY, SessionState.FAILED},
        SessionState.READY: {
            SessionState.QUEUED,
            SessionState.CHECKPOINTING,
            SessionState.RESTORING,
            SessionState.CLOSED,
            SessionState.FAILED,
        },
        SessionState.QUEUED: {
            SessionState.GENERATING,
            SessionState.FAILED,
            SessionState.CLOSED,
        },
        SessionState.GENERATING: {
            SessionState.READY,
            SessionState.AWAITING_TOOLS,
            SessionState.FAILED,
            SessionState.CLOSED,
        },
        SessionState.AWAITING_TOOLS: {
            SessionState.QUEUED,
            SessionState.FAILED,
            SessionState.CLOSED,
        },
        SessionState.CHECKPOINTING: {SessionState.READY, SessionState.FAILED},
        SessionState.RESTORING: {SessionState.READY, SessionState.FAILED},
        SessionState.FAILED: {SessionState.CLOSED},
        SessionState.CLOSED: set(),
    }

    def __init__(self, identity: SessionIdentity):
        self._lock = threading.RLock()
        self._identity = identity
        self._state = SessionState.CREATED
        self._revision = Revision(0)
        self._events: list[Event] = []
        self._pending_tool_batch: Optional[ToolBatch] = None
        self._kv_boundary = 0
        self._created_at = time.time()
        self._updated_at = self._created_at

    @property
    def identity(self) -> SessionIdentity:
        return self._identity

    @property
    def state(self) -> SessionState:
        with self._lock:
            return self._state

    @property
    def revision(self) -> Revision:
        with self._lock:
            return self._revision

    @property
    def events(self) -> list[Event]:
        with self._lock:
            return list(self._events)

    @property
    def pending_tool_batch(self) -> Optional[ToolBatch]:
        with self._lock:
            return self._pending_tool_batch

    @property
    def kv_boundary(self) -> int:
        with self._lock:
            return self._kv_boundary

    def _check_transition(self, target: SessionState) -> None:
        """Raise InvalidStateError if transition is not allowed."""
        allowed = self._ALLOWED_TRANSITIONS.get(self._state, set())
        if target not in allowed:
            raise InvalidStateError(
                f"Cannot transition from {self._state.value} to {target.value}"
            )

    def transition_to(self, target: SessionState) -> None:
        """Transition to a new state, enforcing the state machine."""
        with self._lock:
            self._check_transition(target)
            self._state = target
            self._updated_at = time.time()

    def mark_ready(self) -> None:
        """Mark session as ready (from CREATED)."""
        self.transition_to(SessionState.READY)

    def mark_queued(self) -> None:
        """Mark session as queued (from READY)."""
        self.transition_to(SessionState.QUEUED)

    def mark_generating(self) -> None:
        """Mark session as generating (from QUEUED)."""
        self.transition_to(SessionState.GENERATING)

    def mark_awaiting_tools(self) -> None:
        """Mark session as awaiting tools (from GENERATING)."""
        self.transition_to(SessionState.AWAITING_TOOLS)

    def mark_ready_from_generating(self) -> None:
        """Mark session as ready after normal generation (from GENERATING)."""
        self.transition_to(SessionState.READY)

    def mark_queued_from_tools(self) -> None:
        """Mark session as queued after tool batch committed (from AWAITING_TOOLS)."""
        self.transition_to(SessionState.QUEUED)

    def mark_failed(self) -> None:
        """Mark session as failed (from any state)."""
        with self._lock:
            self._state = SessionState.FAILED
            self._updated_at = time.time()

    def mark_closed(self) -> None:
        """Mark session as closed (from READY or FAILED)."""
        self.transition_to(SessionState.CLOSED)

    def append_event(self, event: Event) -> None:
        """Append an event to the transcript and advance revision."""
        with self._lock:
            self._events.append(event)
            self._revision = self._revision.next()
            self._updated_at = time.time()

    def set_pending_tool_batch(self, batch: Optional[ToolBatch]) -> None:
        """Set or clear the pending tool batch."""
        with self._lock:
            self._pending_tool_batch = batch
            self._updated_at = time.time()

    def advance_kv_boundary(self, boundary: int) -> None:
        """Advance the KV boundary after successful generation."""
        with self._lock:
            if boundary < self._kv_boundary:
                raise InvalidStateError(
                    f"KV boundary cannot decrease: {boundary} < {self._kv_boundary}"
                )
            self._kv_boundary = boundary
            self._updated_at = time.time()

    def snapshot(self) -> SessionSnapshot:
        """Create a snapshot of the current session state."""
        with self._lock:
            checksum = SessionSnapshot.compute_checksum(
                self._identity,
                self._revision,
                self._events,
                self._kv_boundary,
            )
            return SessionSnapshot(
                identity=self._identity,
                state=self._state,
                current_revision=self._revision,
                events=list(self._events),
                pending_tool_batch=self._pending_tool_batch,
                kv_boundary=self._kv_boundary,
                checksum=checksum,
                timestamp=time.time(),
            )

    def restore_from_snapshot(self, snapshot: SessionSnapshot) -> None:
        """Restore session state from a snapshot.

        Validates identity and checksum before restoring.
        """
        with self._lock:
            if self._identity != snapshot.identity:
                raise InvalidStateError("Cannot restore: identity mismatch")

            expected_checksum = SessionSnapshot.compute_checksum(
                snapshot.identity,
                snapshot.current_revision,
                snapshot.events,
                snapshot.kv_boundary,
            )
            if snapshot.checksum != expected_checksum:
                raise InvalidStateError("Cannot restore: checksum mismatch")

            self._state = snapshot.state
            self._revision = snapshot.current_revision
            self._events = list(snapshot.events)
            self._pending_tool_batch = snapshot.pending_tool_batch
            self._kv_boundary = snapshot.kv_boundary
            self._updated_at = time.time()