"""Session types: identity, revisions, events, operations, statuses, and typed errors."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class SessionError(Exception):
    """Base class for session errors."""

    pass


class SessionNotFoundError(SessionError):
    pass


class InvalidStateError(SessionError):
    pass


class StaleRevisionError(SessionError):
    pass


class IdempotencyConflictError(SessionError):
    pass


class QueueFullError(SessionError):
    pass


class GenerationError(SessionError):
    pass


class CancelledError(SessionError):
    pass


class ToolBatchError(SessionError):
    pass


class SessionState(Enum):
    CREATED = "created"
    READY = "ready"
    QUEUED = "queued"
    GENERATING = "generating"
    AWAITING_TOOLS = "awaiting_tools"
    CHECKPOINTING = "checkpointing"
    RESTORING = "restoring"
    FAILED = "failed"
    CLOSED = "closed"


@dataclass(frozen=True)
class SessionIdentity:
    """Immutable identity that defines a session's behavior."""

    session_id: str
    schema_version: str
    model_hash: str
    tokenizer_hash: str
    template_id: str
    system_instruction_hash: str
    tool_registry_hash: str
    kv_format: str
    context_capacity: int

    @staticmethod
    def new_session_id() -> str:
        return "sess_" + uuid.uuid4().hex

    def fingerprint(self) -> str:
        data = json.dumps(
            {
                "schema_version": self.schema_version,
                "model_hash": self.model_hash,
                "tokenizer_hash": self.tokenizer_hash,
                "template_id": self.template_id,
                "system_instruction_hash": self.system_instruction_hash,
                "tool_registry_hash": self.tool_registry_hash,
                "kv_format": self.kv_format,
                "context_capacity": self.context_capacity,
            },
            sort_keys=True,
        )
        return hashlib.sha256(data.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class Revision:
    """Monotonically increasing session revision."""

    number: int

    def next(self) -> "Revision":
        return Revision(self.number + 1)

    def __str__(self) -> str:
        return f"rev_{self.number}"


class EventKind(Enum):
    USER_MESSAGE = "user_message"
    ASSISTANT_MESSAGE = "assistant_message"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    COMPACTION = "compaction"
    SYSTEM = "system"


@dataclass(frozen=True)
class Event:
    """Immutable transcript event."""

    event_id: str
    kind: EventKind
    sequence: int
    parent_revision: Revision
    content: dict[str, Any]
    content_hash: str
    timestamp: float
    metadata: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def new_id() -> str:
        return "evt_" + uuid.uuid4().hex

    @staticmethod
    def compute_hash(kind: EventKind, content: dict[str, Any]) -> str:
        data = json.dumps({"kind": kind.value, "content": content}, sort_keys=True)
        return hashlib.sha256(data.encode()).hexdigest()[:16]


class OperationStatus(Enum):
    PENDING = "pending"
    QUEUED = "queued"
    GENERATING = "generating"
    AWAITING_TOOLS = "awaiting_tools"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class Operation:
    """A mutation or generation request."""

    operation_id: str
    session_id: str
    idempotency_key: str
    expected_revision: Revision
    kind: EventKind
    payload: dict[str, Any]
    status: OperationStatus = OperationStatus.PENDING
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    result: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    queue_position: Optional[int] = None

    @staticmethod
    def new_id() -> str:
        return "op_" + uuid.uuid4().hex

    @staticmethod
    def compute_payload_hash(payload: dict[str, Any]) -> str:
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class ToolCall:
    """A tool call requested by the assistant."""

    call_id: str
    name: str
    arguments: dict[str, Any]
    declared_order: int

    @staticmethod
    def new_id() -> str:
        return "call_" + uuid.uuid4().hex


@dataclass(frozen=True)
class ToolResult:
    """Result of a tool execution."""

    call_id: str
    output: Any
    is_error: bool = False
    error_message: Optional[str] = None

    @staticmethod
    def new_id() -> str:
        return "res_" + uuid.uuid4().hex


@dataclass
class ToolBatch:
    """A group of tool calls and their results."""

    parent_revision: Revision
    calls: list[ToolCall]
    results: dict[str, ToolResult] = field(default_factory=dict)
    committed: bool = False

    def is_complete(self) -> bool:
        return all(c.call_id in self.results for c in self.calls)

    def validate_results(self) -> list[str]:
        errors = []
        call_ids = {c.call_id for c in self.calls}
        result_ids = set(self.results.keys())
        unknown = result_ids - call_ids
        if unknown:
            errors.append(f"Unknown call IDs: {unknown}")
        missing = call_ids - result_ids
        if missing:
            errors.append(f"Missing results for: {missing}")
        return errors


@dataclass
class GenerationResult:
    """Result of a model generation."""

    text: str
    finish_reason: str
    n_tokens: int
    n_cached: int
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning: Optional[str] = None
    logprobs: Optional[list[dict[str, Any]]] = None
    prefill_ms: Optional[float] = None
    decode_ms: Optional[float] = None


@dataclass
class SessionSnapshot:
    """Complete session state for checkpoint/restore."""

    identity: SessionIdentity
    state: SessionState
    current_revision: Revision
    events: list[Event]
    pending_tool_batch: Optional[ToolBatch]
    kv_boundary: int
    checksum: str
    timestamp: float

    @staticmethod
    def compute_checksum(
        identity: SessionIdentity,
        revision: Revision,
        events: list[Event],
        kv_boundary: int,
    ) -> str:
        data = {
            "identity_fingerprint": identity.fingerprint(),
            "revision": revision.number,
            "event_count": len(events),
            "last_event_hash": events[-1].content_hash if events else None,
            "kv_boundary": kv_boundary,
        }
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]
