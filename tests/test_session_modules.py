"""Behavior tests for session modules: state machine, event ledger, checkpoint round-trip."""

import dataclasses
import sys
import tempfile
from pathlib import Path

import pytest

# Add scripts to path
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from session.checkpoint import CheckpointManager, SessionManifest  # noqa: E402
from session.ledger import EventLedger  # noqa: E402
from session.state import InvalidStateError, SessionState_  # noqa: E402
from session.types import EventKind, Revision, SessionIdentity, SessionState  # noqa: E402


def make_identity(session_id="test-session"):
    return SessionIdentity(
        session_id=session_id,
        schema_version="1.0",
        model_hash="model-hash",
        tokenizer_hash="tok-hash",
        template_id="default",
        system_instruction_hash="sys-hash",
        tool_registry_hash="tools-hash",
        kv_format="fp16",
        context_capacity=4096,
    )


class TestSessionStateMachine:
    def test_happy_path_transitions(self):
        s = SessionState_(make_identity())
        assert s.state == SessionState.CREATED
        s.mark_ready()
        assert s.state == SessionState.READY
        s.mark_queued()
        assert s.state == SessionState.QUEUED
        s.mark_generating()
        assert s.state == SessionState.GENERATING
        s.mark_ready_from_generating()
        assert s.state == SessionState.READY

    def test_tool_batch_path(self):
        s = SessionState_(make_identity())
        s.mark_ready()
        s.mark_queued()
        s.mark_generating()
        s.mark_awaiting_tools()
        assert s.state == SessionState.AWAITING_TOOLS
        s.mark_queued_from_tools()
        assert s.state == SessionState.QUEUED

    def test_illegal_transition_raises(self):
        s = SessionState_(make_identity())
        # CREATED -> GENERATING is not allowed
        with pytest.raises(InvalidStateError):
            s.mark_generating()
        assert s.state == SessionState.CREATED

    def test_closed_is_terminal(self):
        s = SessionState_(make_identity())
        s.mark_ready()
        s.mark_closed()
        assert s.state == SessionState.CLOSED
        with pytest.raises(InvalidStateError):
            s.mark_queued()

    def test_append_event_advances_revision(self):
        s = SessionState_(make_identity())
        ledger = EventLedger()
        e1 = ledger.append(EventKind.USER_MESSAGE, {"text": "hi"}, Revision(0))
        s.append_event(e1)
        assert s.revision.number == 1
        assert s.events == [e1]


class TestEventLedger:
    def test_append_and_get(self):
        ledger = EventLedger()
        e = ledger.append(EventKind.USER_MESSAGE, {"text": "hello"}, Revision(0))
        assert e.kind == EventKind.USER_MESSAGE
        assert ledger.get(e.event_id) is e
        assert ledger.get("missing-id") is None

    def test_get_range(self):
        ledger = EventLedger()
        events = [
            ledger.append(EventKind.USER_MESSAGE, {"text": str(i)}, Revision(i)) for i in range(5)
        ]
        assert ledger.get_range(1, 3) == events[1:3]

    def test_verify_integrity_clean(self):
        ledger = EventLedger()
        ledger.append(EventKind.USER_MESSAGE, {"text": "a"}, Revision(0))
        ledger.append(EventKind.ASSISTANT_MESSAGE, {"text": "b"}, Revision(1))
        assert ledger.verify_integrity() == []

    def test_verify_integrity_detects_tampering(self):
        ledger = EventLedger()
        e = ledger.append(EventKind.USER_MESSAGE, {"text": "a"}, Revision(0))
        e.content["text"] = "tampered"
        assert ledger.verify_integrity() != []


class TestCheckpointManager:
    def _manifest(self, ledger, session_id="ckpt-test"):
        identity = make_identity(session_id)
        s = SessionState_(identity)
        s.mark_ready()
        for i in range(3):
            s.append_event(ledger.append(EventKind.USER_MESSAGE, {"text": str(i)}, Revision(i)))
        return (
            identity,
            s,
            SessionManifest.from_session(identity, s.state, s.revision, s.events, kv_boundary=0),
        )

    def test_save_load_round_trip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = CheckpointManager(checkpoint_dir=tmpdir)
            ledger = EventLedger()
            identity, state, manifest = self._manifest(ledger)
            path = mgr.save(identity.session_id, manifest, state.events)
            assert Path(path).exists()
            assert mgr.exists(identity.session_id)

            loaded_manifest, loaded_events = mgr.load(identity.session_id)
            assert loaded_manifest.session_id == identity.session_id
            assert loaded_manifest.revision == manifest.revision
            assert [e.event_id for e in loaded_events] == [e.event_id for e in state.events]
            assert [e.content for e in loaded_events] == [e.content for e in state.events]

    def test_load_with_expected_identity_mismatch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = CheckpointManager(checkpoint_dir=tmpdir)
            ledger = EventLedger()
            identity, state, manifest = self._manifest(ledger)
            mgr.save(identity.session_id, manifest, state.events)

            other = dataclasses.replace(identity, model_hash="different-model")
            with pytest.raises(InvalidStateError):
                mgr.load(identity.session_id, expected_identity=other)

    def test_delete(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = CheckpointManager(checkpoint_dir=tmpdir)
            ledger = EventLedger()
            identity, state, manifest = self._manifest(ledger)
            mgr.save(identity.session_id, manifest, state.events)
            assert mgr.delete(identity.session_id) is True
            assert mgr.exists(identity.session_id) is False
            assert mgr.delete(identity.session_id) is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
