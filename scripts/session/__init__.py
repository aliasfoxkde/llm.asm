"""Single-agent session coordinator package."""

from .adapter import FakeEngineAdapter, SessionEngineAdapter
from .checkpoint import CheckpointManager, SessionManifest
from .context_budget import AgentProfile, ContextBudget, ContextBudgetManager, ProfileName
from .coordinator import SessionCoordinator
from .engine_adapter import ServerEngineAdapter
from .ledger import EventLedger
from .prompt_ledger import SegmentIdentity, TokenLedger, build_prompt_segments
from .state import SessionState_
from .transactions import TransactionManager
from .types import (
    CancelledError,
    Event,
    EventKind,
    GenerationError,
    GenerationResult,
    IdempotencyConflictError,
    InvalidStateError,
    Operation,
    OperationStatus,
    QueueFullError,
    Revision,
    SessionError,
    SessionIdentity,
    SessionNotFoundError,
    SessionSnapshot,
    SessionState,
    StaleRevisionError,
    ToolBatch,
    ToolCall,
    ToolResult,
)

__all__ = [
    "AgentProfile",
    "CancelledError",
    "CheckpointManager",
    "ContextBudget",
    "ContextBudgetManager",
    "Event",
    "EventKind",
    "EventLedger",
    "FakeEngineAdapter",
    "GenerationError",
    "GenerationResult",
    "IdempotencyConflictError",
    "InvalidStateError",
    "Operation",
    "OperationStatus",
    "ProfileName",
    "QueueFullError",
    "Revision",
    "SegmentIdentity",
    "ServerEngineAdapter",
    "SessionCoordinator",
    "SessionEngineAdapter",
    "SessionError",
    "SessionIdentity",
    "SessionManifest",
    "SessionNotFoundError",
    "SessionSnapshot",
    "SessionState",
    "SessionState_",
    "StaleRevisionError",
    "ToolBatch",
    "ToolCall",
    "ToolResult",
    "TokenLedger",
    "TransactionManager",
    "build_prompt_segments",
]
