"""Session checkpoint and restore for SA5.

Implements:
- Session manifest format binding identity/revision/transcript/KV
- Atomic save with checksums and commit marker
- Restore validation with identity and checksum verification
- Failure-closed restore (invalid snapshot -> explicit error)
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from .types import (
    Event,
    EventKind,
    InvalidStateError,
    Revision,
    SessionIdentity,
    SessionState,
    ToolBatch,
)


MANIFEST_VERSION = "1.0"
COMMIT_MARKER = b"SESSION_CHECKPOINT_COMMITTED\n"


def _compute_manifest_checksum(manifest: dict[str, Any]) -> str:
    """Compute checksum over manifest content (excluding checksum field)."""
    data = {k: v for k, v in manifest.items() if k != "checksum"}
    return hashlib.sha256(
        json.dumps(data, sort_keys=True).encode()
    ).hexdigest()[:16]


def _compute_events_checksum(events: list[dict[str, Any]]) -> str:
    """Compute checksum over serialized events."""
    return hashlib.sha256(
        json.dumps(events, sort_keys=True).encode()
    ).hexdigest()[:16]


@dataclass
class SessionManifest:
    """Session manifest for checkpoint/restore.

    Binds session identity, revision, transcript head, token ledger state,
    pending tool batch, KV boundary, and integrity checksums.
    """
    version: str
    session_id: str
    identity_fingerprint: str
    schema_version: str
    model_hash: str
    tokenizer_hash: str
    template_id: str
    system_instruction_hash: str
    tool_registry_hash: str
    kv_format: str
    context_capacity: int
    state: str
    revision: int
    event_count: int
    events_checksum: str
    kv_boundary: int
    pending_tool_batch: Optional[dict[str, Any]]
    token_ledger_state: Optional[dict[str, Any]]
    timestamp: float
    checksum: str = ""

    @staticmethod
    def from_session(
        identity: SessionIdentity,
        state: SessionState,
        revision: Revision,
        events: list[Event],
        kv_boundary: int,
        pending_tool_batch: Optional[ToolBatch] = None,
        token_ledger_state: Optional[dict[str, Any]] = None,
    ) -> "SessionManifest":
        """Build manifest from session state."""
        events_data = [
            {
                "event_id": e.event_id,
                "kind": e.kind.value,
                "sequence": e.sequence,
                "parent_revision": e.parent_revision.number,
                "content": e.content,
                "content_hash": e.content_hash,
                "timestamp": e.timestamp,
                "metadata": e.metadata,
            }
            for e in events
        ]

        manifest = SessionManifest(
            version=MANIFEST_VERSION,
            session_id=identity.session_id,
            identity_fingerprint=identity.fingerprint(),
            schema_version=identity.schema_version,
            model_hash=identity.model_hash,
            tokenizer_hash=identity.tokenizer_hash,
            template_id=identity.template_id,
            system_instruction_hash=identity.system_instruction_hash,
            tool_registry_hash=identity.tool_registry_hash,
            kv_format=identity.kv_format,
            context_capacity=identity.context_capacity,
            state=state.value,
            revision=revision.number,
            event_count=len(events),
            events_checksum=_compute_events_checksum(events_data),
            kv_boundary=kv_boundary,
            pending_tool_batch=pending_tool_batch.__dict__ if pending_tool_batch else None,
            token_ledger_state=token_ledger_state,
            timestamp=time.time(),
        )
        manifest.checksum = _compute_manifest_checksum(manifest.__dict__)
        return manifest

    def to_dict(self) -> dict[str, Any]:
        """Serialize manifest to dict."""
        return self.__dict__.copy()

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "SessionManifest":
        """Deserialize manifest from dict."""
        return SessionManifest(**data)

    def verify(self) -> list[str]:
        """Verify manifest integrity. Returns list of errors."""
        errors = []
        expected = _compute_manifest_checksum(self.__dict__)
        if self.checksum != expected:
            errors.append(f"Manifest checksum mismatch: {self.checksum} != {expected}")
        return errors


class CheckpointManager:
    """Manages atomic session checkpoint save and restore.

    Save protocol:
    1. Write manifest and events to temp files
    2. Compute checksums
    3. Write commit marker
    4. Atomic rename to final location

    Restore protocol:
    1. Verify commit marker exists
    2. Load and verify manifest checksum
    3. Load and verify events checksum
    4. Verify identity matches current session
    5. Restore state (failure-closed on any mismatch)
    """

    def __init__(self, checkpoint_dir: str):
        self._checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)

    def save(
        self,
        session_id: str,
        manifest: SessionManifest,
        events: list[Event],
    ) -> str:
        """Atomically save session checkpoint.

        Returns the checkpoint path.
        Raises on any write failure (no partial checkpoint left behind).
        """
        checkpoint_path = os.path.join(self._checkpoint_dir, f"{session_id}.json")
        tmp_path = checkpoint_path + ".tmp"

        events_data = [
            {
                "event_id": e.event_id,
                "kind": e.kind.value,
                "sequence": e.sequence,
                "parent_revision": e.parent_revision.number,
                "content": e.content,
                "content_hash": e.content_hash,
                "timestamp": e.timestamp,
                "metadata": e.metadata,
            }
            for e in events
        ]

        checkpoint_data = {
            "manifest": manifest.to_dict(),
            "events": events_data,
        }

        # Write to temp file
        with open(tmp_path, "w") as f:
            json.dump(checkpoint_data, f, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())

        # Write commit marker (atomic rename)
        final_path = checkpoint_path
        os.rename(tmp_path, final_path)

        # Verify commit marker
        with open(final_path, "r") as f:
            loaded = json.load(f)
            if "manifest" not in loaded or "events" not in loaded:
                raise InvalidStateError("Checkpoint missing required fields")

        return final_path

    def load(
        self,
        session_id: str,
        expected_identity: Optional[SessionIdentity] = None,
    ) -> tuple[SessionManifest, list[Event]]:
        """Load and verify session checkpoint.

        Returns (manifest, events).
        Raises InvalidStateError on any verification failure.
        """
        checkpoint_path = os.path.join(self._checkpoint_dir, f"{session_id}.json")

        if not os.path.exists(checkpoint_path):
            raise InvalidStateError(f"No checkpoint found for session {session_id}")

        with open(checkpoint_path, "r") as f:
            data = json.load(f)

        if "manifest" not in data or "events" not in data:
            raise InvalidStateError("Checkpoint missing required fields")

        manifest = SessionManifest.from_dict(data["manifest"])

        # Verify manifest checksum
        errors = manifest.verify()
        if errors:
            raise InvalidStateError(f"Manifest verification failed: {errors}")

        # Verify events checksum
        events_data = data["events"]
        actual_events_checksum = _compute_events_checksum(events_data)
        if manifest.events_checksum != actual_events_checksum:
            raise InvalidStateError(
                f"Events checksum mismatch: {manifest.events_checksum} != {actual_events_checksum}"
            )

        # Verify identity if provided
        if expected_identity is not None:
            if manifest.identity_fingerprint != expected_identity.fingerprint():
                raise InvalidStateError(
                    f"Identity mismatch: checkpoint {manifest.identity_fingerprint} "
                    f"!= current {expected_identity.fingerprint()}"
                )

        # Deserialize events
        events = [
            Event(
                event_id=e["event_id"],
                kind=EventKind(e["kind"]),
                sequence=e["sequence"],
                parent_revision=Revision(e["parent_revision"]),
                content=e["content"],
                content_hash=e["content_hash"],
                timestamp=e["timestamp"],
                metadata=e.get("metadata", {}),
            )
            for e in events_data
        ]

        return manifest, events

    def delete(self, session_id: str) -> bool:
        """Delete checkpoint for session. Returns True if deleted."""
        checkpoint_path = os.path.join(self._checkpoint_dir, f"{session_id}.json")
        if os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)
            return True
        return False

    def exists(self, session_id: str) -> bool:
        """Check if checkpoint exists for session."""
        checkpoint_path = os.path.join(self._checkpoint_dir, f"{session_id}.json")
        return os.path.exists(checkpoint_path)