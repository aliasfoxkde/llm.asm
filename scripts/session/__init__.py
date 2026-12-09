"""Single-agent session coordinator package."""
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
from .state import SessionState_
from .adapter import FakeEngineAdapter, SessionEngineAdapter
from .ledger import EventLedger
from .transactions import TransactionManager
from .coordinator import SessionCoordinator
from .checkpoint import CheckpointManager, SessionManifest
from .context_budget import AgentProfile, ContextBudget, ContextBudgetManager, ProfileName
from .prompt_ledger import SegmentIdentity, TokenLedger, build_prompt_segments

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
    "SessionCoordinator",
    "SessionError",
    "SessionEngineAdapter",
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