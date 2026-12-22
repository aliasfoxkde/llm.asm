"""Tests for session checkpoint module."""

from __future__ import annotations

import os
import tempfile

import pytest

from session.checkpoint import CheckpointManager, SessionManifest
from session.types import (
    Event,
    EventKind,
    InvalidStateError,
    Revision,
    SessionIdentity,
    SessionState,
)


def test_session_manifest_initialization() -> None:
    """SessionManifest initializes with expected fields."""
    manifest = SessionManifest(
        version="1.0",
        session_id="test-session",
        identity_fingerprint="abc123",
        schema_version="1.0",
        model_hash="abc123",
        tokenizer_hash="def456",
        template_id="template-1",
        system_instruction_hash="ghi789",
        tool_registry_hash="jkl012",
        kv_format="q8_0",
        context_capacity=4096,
        state="ready",
        revision=0,
        event_count=0,
        events_checksum="abc123",
        kv_boundary=0,
        pending_tool_batch=None,
        token_ledger_state=None,
        timestamp=1234567890.0,
    )
    assert manifest.session_id == "test-session"
    assert manifest.state == "ready"


def test_checkpoint_manager_initialization() -> None:
    """CheckpointManager initializes with checkpoint path."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "checkpoints")
        manager = CheckpointManager(path)
        # CheckpointManager stores path internally
        assert manager is not None


def test_checkpoint_manager_save() -> None:
    """CheckpointManager.save() creates checkpoint file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "checkpoints")
        manager = CheckpointManager(path)

        event = Event(
            event_id="evt-1",
            kind=EventKind.USER_MESSAGE,
            sequence=0,
            parent_revision=Revision(number=0),
            content={"text": "test"},
            content_hash="abc123",
            timestamp=1234567890.0,
        )

        manifest = SessionManifest(
            version="1.0",
            session_id="test-session",
            identity_fingerprint="abc123",
            schema_version="1.0",
            model_hash="abc123",
            tokenizer_hash="def456",
            template_id="template-1",
            system_instruction_hash="ghi789",
            tool_registry_hash="jkl012",
            kv_format="q8_0",
            context_capacity=4096,
            state="ready",
            revision=1,
            event_count=1,
            events_checksum="abc123",
            kv_boundary=10,
            pending_tool_batch=None,
            token_ledger_state=None,
            timestamp=1234567890.0,
        )

        manager.save("test-session", manifest, [event])

        assert manager.exists("test-session")


def test_checkpoint_manager_load() -> None:
    """CheckpointManager.load() restores checkpoint."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "checkpoints")
        manager = CheckpointManager(path)

        event = Event(
            event_id="evt-1",
            kind=EventKind.USER_MESSAGE,
            sequence=0,
            parent_revision=Revision(number=0),
            content={"text": "test"},
            content_hash="abc123",
            timestamp=1234567890.0,
        )

        from session.checkpoint import _compute_events_checksum, _compute_manifest_checksum

        # Compute events checksum
        events_data = [
            {
                "event_id": event.event_id,
                "kind": event.kind.value,
                "sequence": event.sequence,
                "parent_revision": event.parent_revision.number,
                "content": event.content,
                "content_hash": event.content_hash,
                "timestamp": event.timestamp,
                "metadata": event.metadata,
            }
        ]
        events_checksum = _compute_events_checksum(events_data)
        # Verify checksum matches expected value
        assert events_checksum == "5f4a23e5e05ff974"

        manifest = SessionManifest(
            version="1.0",
            session_id="test-session",
            identity_fingerprint="abc123",
            schema_version="1.0",
            model_hash="abc123",
            tokenizer_hash="def456",
            template_id="template-1",
            system_instruction_hash="ghi789",
            tool_registry_hash="jkl012",
            kv_format="q8_0",
            context_capacity=4096,
            state="ready",
            revision=1,
            event_count=1,
            events_checksum=events_checksum,
            kv_boundary=10,
            pending_tool_batch=None,
            token_ledger_state=None,
            timestamp=1234567890.0,
        )

        # Compute checksum for the manifest
        manifest_dict = {
            "version": manifest.version,
            "session_id": manifest.session_id,
            "identity_fingerprint": manifest.identity_fingerprint,
            "schema_version": manifest.schema_version,
            "model_hash": manifest.model_hash,
            "tokenizer_hash": manifest.tokenizer_hash,
            "template_id": manifest.template_id,
            "system_instruction_hash": manifest.system_instruction_hash,
            "tool_registry_hash": manifest.tool_registry_hash,
            "kv_format": manifest.kv_format,
            "context_capacity": manifest.context_capacity,
            "state": manifest.state,
            "revision": manifest.revision,
            "event_count": manifest.event_count,
            "events_checksum": manifest.events_checksum,
            "kv_boundary": manifest.kv_boundary,
            "pending_tool_batch": manifest.pending_tool_batch,
            "token_ledger_state": manifest.token_ledger_state,
            "timestamp": manifest.timestamp,
        }
        manifest.checksum = _compute_manifest_checksum(manifest_dict)

        manager.save("test-session", manifest, [event])

        result = manager.load("test-session")
        # load returns (manifest, events) tuple
        assert isinstance(result, tuple)
        loaded_manifest, loaded_events = result
        assert loaded_manifest.session_id == "test-session"
        assert loaded_manifest.state == "ready"
        assert loaded_manifest.event_count == 1
        assert len(loaded_events) == 1


def test_checkpoint_manager_exists() -> None:
    """CheckpointManager.exists() checks if checkpoint exists."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "checkpoints")
        manager = CheckpointManager(path)

        assert not manager.exists("test-session")

        manifest = SessionManifest(
            version="1.0",
            session_id="test-session",
            identity_fingerprint="abc123",
            schema_version="1.0",
            model_hash="abc123",
            tokenizer_hash="def456",
            template_id="template-1",
            system_instruction_hash="ghi789",
            tool_registry_hash="jkl012",
            kv_format="q8_0",
            context_capacity=4096,
            state="ready",
            revision=0,
            event_count=0,
            events_checksum="abc123",
            kv_boundary=0,
            pending_tool_batch=None,
            token_ledger_state=None,
            timestamp=1234567890.0,
        )

        manager.save("test-session", manifest, [])

        assert manager.exists("test-session")


def test_manifest_from_session() -> None:
    """SessionManifest.from_session() builds a verified manifest from session state."""
    identity = SessionIdentity(
        session_id="test-session",
        schema_version="1.0",
        model_hash="abc123",
        tokenizer_hash="def456",
        template_id="template-1",
        system_instruction_hash="ghi789",
        tool_registry_hash="jkl012",
        kv_format="q8_0",
        context_capacity=4096,
    )
    event = Event(
        event_id="evt-1",
        kind=EventKind.USER_MESSAGE,
        sequence=0,
        parent_revision=Revision(0),
        content={"text": "hello"},
        content_hash="hash123",
        timestamp=1234567890.0,
    )
    manifest = SessionManifest.from_session(
        identity=identity,
        state=SessionState.READY,
        revision=Revision(1),
        events=[event],
        kv_boundary=10,
    )
    assert manifest.session_id == "test-session"
    assert manifest.event_count == 1
    assert manifest.kv_boundary == 10
    assert manifest.verify() == []


def test_manifest_to_dict_from_dict_roundtrip() -> None:
    """SessionManifest to_dict/from_dict round-trips."""
    manifest = SessionManifest(
        version="1.0",
        session_id="test-session",
        identity_fingerprint="abc123",
        schema_version="1.0",
        model_hash="abc123",
        tokenizer_hash="def456",
        template_id="template-1",
        system_instruction_hash="ghi789",
        tool_registry_hash="jkl012",
        kv_format="q8_0",
        context_capacity=4096,
        state="ready",
        revision=0,
        event_count=0,
        events_checksum="abc123",
        kv_boundary=0,
        pending_tool_batch=None,
        token_ledger_state=None,
        timestamp=1234567890.0,
    )
    data = manifest.to_dict()
    restored = SessionManifest.from_dict(data)
    assert restored.session_id == manifest.session_id
    assert restored.checksum == manifest.checksum


def test_manifest_verify_detects_tampering() -> None:
    """SessionManifest.verify() reports checksum mismatch after tampering."""
    manifest = SessionManifest(
        version="1.0",
        session_id="test-session",
        identity_fingerprint="abc123",
        schema_version="1.0",
        model_hash="abc123",
        tokenizer_hash="def456",
        template_id="template-1",
        system_instruction_hash="ghi789",
        tool_registry_hash="jkl012",
        kv_format="q8_0",
        context_capacity=4096,
        state="ready",
        revision=0,
        event_count=0,
        events_checksum="abc123",
        kv_boundary=0,
        pending_tool_batch=None,
        token_ledger_state=None,
        timestamp=1234567890.0,
    )
    manifest.session_id = "tampered"
    errors = manifest.verify()
    assert len(errors) == 1
    assert "checksum mismatch" in errors[0]


def test_checkpoint_manager_delete() -> None:
    """CheckpointManager.delete() removes the checkpoint file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "checkpoints")
        manager = CheckpointManager(path)

        manifest = SessionManifest(
            version="1.0",
            session_id="test-session",
            identity_fingerprint="abc123",
            schema_version="1.0",
            model_hash="abc123",
            tokenizer_hash="def456",
            template_id="template-1",
            system_instruction_hash="ghi789",
            tool_registry_hash="jkl012",
            kv_format="q8_0",
            context_capacity=4096,
            state="ready",
            revision=0,
            event_count=0,
            events_checksum="abc123",
            kv_boundary=0,
            pending_tool_batch=None,
            token_ledger_state=None,
            timestamp=1234567890.0,
        )
        manager.save("test-session", manifest, [])
        assert manager.exists("test-session")
        assert manager.delete("test-session") is True
        assert not manager.exists("test-session")
        # Deleting again returns False
        assert manager.delete("test-session") is False


def test_checkpoint_load_identity_mismatch() -> None:
    """CheckpointManager.load() rejects a checkpoint from a different identity."""
    from session.checkpoint import _compute_events_checksum, _compute_manifest_checksum

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "checkpoints")
        manager = CheckpointManager(path)

        manifest = SessionManifest(
            version="1.0",
            session_id="test-session",
            identity_fingerprint="abc123",
            schema_version="1.0",
            model_hash="abc123",
            tokenizer_hash="def456",
            template_id="template-1",
            system_instruction_hash="ghi789",
            tool_registry_hash="jkl012",
            kv_format="q8_0",
            context_capacity=4096,
            state="ready",
            revision=0,
            event_count=0,
            events_checksum=_compute_events_checksum([]),
            kv_boundary=0,
            pending_tool_batch=None,
            token_ledger_state=None,
            timestamp=1234567890.0,
        )
        manifest.checksum = _compute_manifest_checksum(manifest.__dict__)
        manager.save("test-session", manifest, [])

        other_identity = SessionIdentity(
            session_id="other-session",
            schema_version="1.0",
            model_hash="zzz999",
            tokenizer_hash="def456",
            template_id="template-1",
            system_instruction_hash="ghi789",
            tool_registry_hash="jkl012",
            kv_format="q8_0",
            context_capacity=4096,
        )
        with pytest.raises(InvalidStateError, match="Identity mismatch"):
            manager.load("test-session", expected_identity=other_identity)
