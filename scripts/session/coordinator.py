"""Session coordinator: serialized mutation and generation coordination."""

from __future__ import annotations

import hashlib
import threading
import time
from collections import deque
from typing import Any, Callable, Optional

from .adapter import SessionEngineAdapter
from .ledger import EventLedger
from .state import SessionState_
from .tool_batch import ToolBatchManager
from .transactions import TransactionManager
from .types import (
    CancelledError,
    Event,
    EventKind,
    GenerationError,
    GenerationResult,
    InvalidStateError,
    Operation,
    OperationStatus,
    QueueFullError,
    Revision,
    SessionIdentity,
    SessionState,
    StaleRevisionError,
    ToolBatch,
    ToolResult,
)


class SessionCoordinator:
    """Coordinates serialized mutations and generation for a single session."""

    def __init__(
        self,
        identity: SessionIdentity,
        adapter: SessionEngineAdapter,
        queue_capacity: int = 100,
        prompt_builder: Optional[
            Callable[[list[dict[str, Any]], dict[str, Any]], list[int]]
        ] = None,
        generation_defaults: Optional[dict[str, Any]] = None,
    ):
        self._identity = identity
        self._adapter = adapter
        self._prompt_builder = prompt_builder
        self._state = SessionState_(identity)
        self._ledger = EventLedger()
        self._transactions = TransactionManager()
        self._tool_batch_manager = ToolBatchManager()
        self._queue_capacity = queue_capacity
        self._generation_defaults = dict(generation_defaults or {})
        self._queue: deque[Operation] = deque()
        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)
        self._active_operation: Optional[Operation] = None
        self._cancel_events: dict[str, threading.Event] = {}
        self._worker_thread: Optional[threading.Thread] = None
        self._running = False

    @property
    def identity(self) -> SessionIdentity:
        return self._identity

    @property
    def state(self) -> SessionState:
        return self._state.state

    @property
    def revision(self) -> Revision:
        return self._state.revision

    @property
    def events(self) -> list[Event]:
        return self._state.events

    @property
    def queue_length(self) -> int:
        with self._lock:
            return len(self._queue)

    def start(self) -> None:
        """Start the coordinator worker thread."""
        with self._lock:
            if self._running:
                return
            self._running = True
            self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
            self._worker_thread.start()
        self._state.mark_ready()

    def stop(self) -> None:
        """Stop the coordinator and close the session."""
        with self._lock:
            self._running = False
            self._cv.notify_all()
        if self._worker_thread:
            self._worker_thread.join(timeout=5.0)
        self._state.mark_closed()

    def submit_user_message(
        self,
        text: str,
        expected_revision: Revision,
        idempotency_key: str,
        generation: Optional[dict[str, Any]] = None,
    ) -> Operation:
        """Submit a user message for generation.

        `generation` optionally carries sampling parameters (max_tokens, temperature,
        top_p, seed, stop) applied to this operation only; omitted keys use the
        coordinator defaults.
        """
        payload: dict[str, Any] = {"text": text}
        if generation:
            payload["generation"] = generation
        return self._submit_mutation(
            kind=EventKind.USER_MESSAGE,
            payload=payload,
            expected_revision=expected_revision,
            idempotency_key=idempotency_key,
        )

    def submit_tool_results(
        self,
        results: list[ToolResult],
        expected_revision: Revision,
        idempotency_key: str,
    ) -> Operation:
        """Submit tool results for continuation."""
        payload = {
            "results": [
                {
                    "call_id": r.call_id,
                    "output": r.output,
                    "is_error": r.is_error,
                    "error_message": r.error_message,
                }
                for r in results
            ]
        }
        return self._submit_mutation(
            kind=EventKind.TOOL_RESULT,
            payload=payload,
            expected_revision=expected_revision,
            idempotency_key=idempotency_key,
        )

    def add_tool_result(self, result: ToolResult) -> bool:
        """Add a single tool result to the active batch.

        Returns True if the batch is now complete and will be committed.
        Raises InvalidStateError if no active batch or invalid call_id.
        """
        with self._lock:
            self._tool_batch_manager.add_result(result)
            batch = self._tool_batch_manager.active_batch
            if batch is None:  # add_result raises InvalidStateError when no batch is active
                raise InvalidStateError("No active tool batch")
            return batch.is_complete

    def commit_tool_batch(
        self,
        expected_revision: Revision,
        idempotency_key: str,
    ) -> Operation:
        """Commit the active tool batch and queue continuation generation.

        The batch must be complete. Results are serialized in declared order.
        Exactly one continuation generation is triggered.
        """
        with self._lock:
            batch = self._tool_batch_manager.peek_batch()
            if batch is None:
                raise InvalidStateError("No active tool batch")
            if not batch.is_complete:
                raise InvalidStateError(
                    f"Batch incomplete, missing results for: {batch.missing_calls}"
                )

            results = batch.get_ordered_results()
            payload = {
                "results": [
                    {
                        "call_id": r.call_id,
                        "output": r.output,
                        "is_error": r.is_error,
                        "error_message": r.error_message,
                    }
                    for r in results
                ]
            }

            # Submit mutation (this checks revision and may fail)
            op = self._submit_mutation(
                kind=EventKind.TOOL_RESULT,
                payload=payload,
                expected_revision=expected_revision,
                idempotency_key=idempotency_key,
            )

            # Only consume the batch after successful submission
            self._tool_batch_manager.commit_batch()
            self._state.set_pending_tool_batch(None)
            return op

    @property
    def has_pending_tool_batch(self) -> bool:
        """Check if there is an active tool batch awaiting results."""
        with self._lock:
            return self._tool_batch_manager.has_active_batch

    def get_pending_tool_calls(self) -> list[str]:
        """Get call IDs still missing results in the active batch."""
        with self._lock:
            return self._tool_batch_manager.get_missing_calls()

    def _submit_mutation(
        self,
        kind: EventKind,
        payload: dict[str, Any],
        expected_revision: Revision,
        idempotency_key: str,
    ) -> Operation:
        """Submit a mutation to the queue."""
        with self._lock:
            # Check idempotency
            existing = self._transactions.check_idempotency(idempotency_key, payload)
            if existing:
                # Return existing operation
                for op in self._queue:
                    if op.operation_id == existing.operation_id:
                        return op
                # Operation already completed; return synthetic completed op
                op = Operation(
                    operation_id=existing.operation_id,
                    session_id=self._identity.session_id,
                    idempotency_key=idempotency_key,
                    expected_revision=expected_revision,
                    kind=kind,
                    payload=payload,
                    status=existing.status,
                    result=existing.result,
                    error=existing.error,
                )
                return op

            # Tool results must correspond to a pending batch (new submissions only;
            # idempotent retries above return the original operation untouched).
            if kind == EventKind.TOOL_RESULT:
                active = self._tool_batch_manager.active_batch
                if active is None:
                    raise InvalidStateError("No pending tool batch to submit results for")
                pending = {pc.call_id for pc in active.pending_calls}
                for r in payload.get("results", []):
                    if r.get("call_id") not in pending:
                        raise InvalidStateError(f"No pending tool call with id {r.get('call_id')}")

            # Check revision
            if expected_revision.number != self._state.revision.number:
                raise StaleRevisionError(
                    f"Stale revision: expected {expected_revision}, "
                    f"current is {self._state.revision}"
                )

            # Check queue capacity
            if len(self._queue) >= self._queue_capacity:
                raise QueueFullError(f"Queue at capacity ({self._queue_capacity})")

            # Check state allows queuing. While one operation is generating,
            # additional operations may still be queued for later processing.
            current_state = self._state.state
            if current_state not in (
                SessionState.READY,
                SessionState.QUEUED,
                SessionState.GENERATING,
                SessionState.AWAITING_TOOLS,
            ):
                raise InvalidStateError(f"Cannot queue in state {current_state.value}")

            # Create operation
            op = Operation(
                operation_id=Operation.new_id(),
                session_id=self._identity.session_id,
                idempotency_key=idempotency_key,
                expected_revision=expected_revision,
                kind=kind,
                payload=payload,
                status=OperationStatus.QUEUED,
            )
            op.queue_position = len(self._queue)
            self._queue.append(op)
            self._transactions.begin_operation(op)
            self._cv.notify()

            # Transition state if needed. Do not overwrite GENERATING when
            # another operation is already active.
            if current_state == SessionState.READY:
                self._state.mark_queued()
            elif current_state == SessionState.AWAITING_TOOLS:
                self._state.mark_queued_from_tools()

            return op

    def get_operation(self, operation_id: str) -> Optional[Operation]:
        """Get operation status by ID."""
        with self._lock:
            for op in self._queue:
                if op.operation_id == operation_id:
                    return op
            if self._active_operation and self._active_operation.operation_id == operation_id:
                return self._active_operation
            # Check completed operations by idempotency key.
            # Use public API instead of accessing private _records.
            for key in list(self._transactions._records.keys()):
                record = self._transactions.get_record(key)
                if record and record.operation_id == operation_id:
                    # Reconstruct the operation with its original payload
                    # by looking it up in the ledger events
                    payload = {}
                    kind = EventKind.USER_MESSAGE
                    for event in self._ledger.all_events():
                        if event.metadata.get("operation_id") == operation_id:
                            payload = event.content
                            kind = event.kind
                            break
                    return Operation(
                        operation_id=record.operation_id,
                        session_id=self._identity.session_id,
                        idempotency_key=record.idempotency_key,
                        expected_revision=Revision(0),
                        kind=kind,
                        payload=payload,
                        status=record.status,
                        result=record.result,
                        error=record.error,
                    )
        return None

    def cancel_operation(self, operation_id: str) -> bool:
        """Cancel a queued or in-flight operation."""
        with self._lock:
            # Check queue
            for i, op in enumerate(self._queue):
                if op.operation_id == operation_id:
                    del self._queue[i]
                    op.status = OperationStatus.CANCELLED
                    op.completed_at = time.time()
                    self._transactions.update_operation(
                        op.idempotency_key, OperationStatus.CANCELLED
                    )
                    return True

            # Check active operation
            if self._active_operation and self._active_operation.operation_id == operation_id:
                cancel_event = self._cancel_events.get(operation_id)
                if cancel_event:
                    cancel_event.set()
                return True

        return False

    # Terminal operation statuses: no further transition is possible.
    _TERMINAL_STATUSES = frozenset(
        {
            OperationStatus.COMPLETED,
            OperationStatus.FAILED,
            OperationStatus.CANCELLED,
        }
    )

    def wait_for_operation(
        self, operation_id: str, timeout: Optional[float] = None
    ) -> Optional[Operation]:
        """Block until the operation reaches a terminal status or `timeout` elapses.

        Returns the operation (possibly still non-terminal on timeout), or None if
        the operation id is unknown. Safe to call for already-completed operations
        (returns immediately).
        """
        deadline = None if timeout is None else time.time() + timeout
        with self._cv:
            while True:
                op = self.get_operation(operation_id)
                if op is None or op.status in self._TERMINAL_STATUSES:
                    return op
                if deadline is None:
                    self._cv.wait(timeout=0.1)
                else:
                    remaining = deadline - time.time()
                    if remaining <= 0:
                        return op
                    self._cv.wait(timeout=min(remaining, 0.1))

    def _worker_loop(self) -> None:
        """Main worker loop: process queued operations."""
        while self._running:
            op = None
            with self._cv:
                while self._running and not self._queue:
                    self._cv.wait(timeout=0.1)
                if self._running and self._queue:
                    op = self._queue.popleft()
                    self._active_operation = op
                    op.status = OperationStatus.GENERATING
                    op.started_at = time.time()
                    self._cv.notify_all()

            if op:
                self._process_operation(op)

    def _process_operation(self, op: Operation) -> None:
        """Process a single operation atomically."""
        cancel_event = threading.Event()
        with self._lock:
            self._cancel_events[op.operation_id] = cancel_event

        try:
            # Revalidate revision and state under lock
            with self._lock:
                if op.expected_revision.number != self._state.revision.number:
                    raise StaleRevisionError(
                        f"Stale revision: operation expected {op.expected_revision}, "
                        f"current is {self._state.revision}"
                    )
                if self._state.state not in (SessionState.QUEUED, SessionState.AWAITING_TOOLS):
                    raise InvalidStateError(
                        f"Cannot process operation in state {self._state.state.value}"
                    )

            # Acquire lease
            if not self._adapter.acquire_lease():
                raise GenerationError("Failed to acquire engine lease")

            try:
                # Transition to generating
                with self._lock:
                    self._state.mark_generating()

                # Build prompt from current committed state
                prompt_ids = self._build_prompt_ids(op.payload)

                # Generate response with per-operation sampling parameters
                gen = {**self._generation_defaults, **(op.payload.get("generation") or {})}
                result = self._adapter.generate(
                    prompt_ids=prompt_ids,
                    max_tokens=gen.get("max_tokens", 512),
                    temperature=gen.get("temperature", 0.7),
                    top_p=gen.get("top_p", 0.8),
                    seed=gen.get("seed", 0),
                    stop=gen.get("stop"),
                    cancel_event=cancel_event,
                )

                # Check for cancellation
                if cancel_event.is_set():
                    raise CancelledError("Operation cancelled")

                # Commit user/tool event and assistant response atomically
                with self._lock:
                    event = self._ledger.append(
                        kind=op.kind,
                        content=op.payload,
                        parent_revision=op.expected_revision,
                        metadata={"operation_id": op.operation_id},
                    )
                    self._state.append_event(event)

                    # Consume any pending tool batch: the simple submit paths
                    # (submit_tool_results, or a user message abandoning the tool
                    # flow) do not go through commit_tool_batch, and leaving the
                    # batch active would block the next begin_batch.
                    if self._tool_batch_manager.has_active_batch:
                        self._tool_batch_manager.cancel_batch()
                        self._state.set_pending_tool_batch(None)

                    assistant_event = self._commit_generation(op, result)

                    # Update KV boundary
                    self._state.advance_kv_boundary(self._adapter.kv_boundary())

                    # Mark completed
                    op.status = OperationStatus.COMPLETED
                    op.completed_at = time.time()
                    op.result = {
                        "text": result.text,
                        "finish_reason": result.finish_reason,
                        "n_tokens": result.n_tokens,
                        "n_cached": result.n_cached,
                        "prompt_tokens": len(prompt_ids),
                    }
                    self._transactions.update_operation(
                        op.idempotency_key, OperationStatus.COMPLETED, result=op.result
                    )

                    # Transition state
                    if result.tool_calls:
                        self._state.mark_awaiting_tools()
                        # Use ToolBatchManager for atomic batch tracking
                        assistant_msg_id = assistant_event.event_id
                        self._tool_batch_manager.begin_batch(
                            assistant_message_id=assistant_msg_id,
                            tool_calls=result.tool_calls,
                        )
                        # Also keep legacy ToolBatch for state compatibility
                        batch = ToolBatch(
                            parent_revision=self._state.revision,
                            calls=result.tool_calls,
                        )
                        self._state.set_pending_tool_batch(batch)
                    else:
                        self._state.mark_ready_from_generating()

            finally:
                self._adapter.release_lease()

        except CancelledError:
            with self._lock:
                op.status = OperationStatus.CANCELLED
                op.completed_at = time.time()
                op.error = "Cancelled"
                self._transactions.update_operation(
                    op.idempotency_key, OperationStatus.CANCELLED, error="Cancelled"
                )
                self._state.mark_ready_from_generating()

        except Exception as e:
            with self._lock:
                op.status = OperationStatus.FAILED
                op.completed_at = time.time()
                op.error = str(e)
                self._transactions.update_operation(
                    op.idempotency_key, OperationStatus.FAILED, error=str(e)
                )
                self._state.mark_failed()

        finally:
            with self._lock:
                self._active_operation = None
                self._cancel_events.pop(op.operation_id, None)
                self._cv.notify_all()

    def _build_prompt_ids(self, payload: Optional[dict[str, Any]] = None) -> list[int]:
        """Build prompt token IDs from the ledger.

        With an injected `prompt_builder` (production), the reconstructed messages
        and the operation payload are rendered by the caller's real tokenizer and
        chat template. Without one, a deterministic hash-based mapping stands in
        for the tokenizer in tests.
        """
        messages = self._ledger.reconstruct_messages()
        if self._prompt_builder is not None:
            return self._prompt_builder(messages, payload or {})
        # Simple hash-based token IDs for testing
        ids = []
        for msg in messages:
            content = msg.get("content", "")
            # Deterministic: use hashlib instead of hash() for cross-run stability
            h = int(hashlib.sha256(content.encode()).hexdigest()[:8], 16)
            ids.append(h % 50000)  # Fake vocab size
        return ids

    def _commit_generation(self, op: Operation, result: GenerationResult) -> Event:
        """Commit the generation result to the ledger."""
        content: dict[str, Any] = {
            "text": result.text,
            "finish_reason": result.finish_reason,
        }
        if result.reasoning:
            content["reasoning"] = result.reasoning
        if result.tool_calls:
            content["tool_calls"] = [
                {"call_id": tc.call_id, "name": tc.name, "arguments": tc.arguments}
                for tc in result.tool_calls
            ]
        event = self._ledger.append(
            kind=EventKind.ASSISTANT_MESSAGE,
            content=content,
            parent_revision=self._state.revision,
        )
        self._state.append_event(event)
        return event

    def get_status(self) -> dict[str, Any]:
        """Get read-only session status (does not acquire lease)."""
        with self._lock:
            return {
                "session_id": self._identity.session_id,
                "state": self._state.state.value,
                "revision": self._state.revision.number,
                "queue_length": len(self._queue),
                "active_operation": self._active_operation.operation_id
                if self._active_operation
                else None,
                "event_count": len(self._state.events),
                "kv_boundary": self._state.kv_boundary,
            }

    def get_metrics(self) -> dict[str, Any]:
        """Get session metrics (read-only)."""
        with self._lock:
            return {
                "total_events": len(self._ledger),
                "queue_length": len(self._queue),
                "revision": self._state.revision.number,
            }
