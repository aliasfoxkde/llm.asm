#!/usr/bin/env python3
"""Tests for session checkpoint/restore (SA5).

Run: python3 scripts/test_session_checkpoint.py -v
"""

import tempfile
import unittest
from typing import Any

from session.checkpoint import (
    CheckpointManager,
    SessionManifest,
)
from session.types import (
    Event,
    EventKind,
    InvalidStateError,
    Revision,
    SessionIdentity,
    SessionState,
)


def make_identity(session_id="sess_test"):
    return SessionIdentity(
        session_id=session_id,
        schema_version="1",
        model_hash="m1",
        tokenizer_hash="t1",
        template_id="qwen3",
        system_instruction_hash="s1",
        tool_registry_hash="tr1",
        kv_format="kv1",
        context_capacity=4096,
    )


def make_events(n=3):
    events = []
    for i in range(n):
        events.append(
            Event(
                event_id=f"evt_{i}",
                kind=EventKind.USER_MESSAGE,
                sequence=i,
                parent_revision=Revision(i),
                content={"text": f"message {i}"},
                content_hash=Event.compute_hash(EventKind.USER_MESSAGE, {"text": f"message {i}"}),
                timestamp=1000.0 + i,
            )
        )
    return events


class TestSessionManifest(unittest.TestCase):
    def test_from_session(self):
        identity = make_identity()
        events = make_events(3)
        manifest = SessionManifest.from_session(
            identity=identity,
            state=SessionState.READY,
            revision=Revision(3),
            events=events,
            kv_boundary=100,
        )
        self.assertEqual(manifest.session_id, "sess_test")
        self.assertEqual(manifest.revision, 3)
        self.assertEqual(manifest.event_count, 3)
        self.assertEqual(manifest.kv_boundary, 100)

    def test_verify_valid(self):
        identity = make_identity()
        events = make_events(2)
        manifest = SessionManifest.from_session(
            identity=identity,
            state=SessionState.READY,
            revision=Revision(2),
            events=events,
            kv_boundary=50,
        )
        errors = manifest.verify()
        self.assertEqual(len(errors), 0)

    def test_verify_corrupted(self):
        identity = make_identity()
        events = make_events(2)
        manifest = SessionManifest.from_session(
            identity=identity,
            state=SessionState.READY,
            revision=Revision(2),
            events=events,
            kv_boundary=50,
        )
        # Corrupt the manifest
        manifest.checksum = "corrupted"
        errors = manifest.verify()
        self.assertGreater(len(errors), 0)

    def test_roundtrip_dict(self):
        identity = make_identity()
        events = make_events(2)
        manifest = SessionManifest.from_session(
            identity=identity,
            state=SessionState.READY,
            revision=Revision(2),
            events=events,
            kv_boundary=50,
        )
        data = manifest.to_dict()
        manifest2 = SessionManifest.from_dict(data)
        self.assertEqual(manifest.session_id, manifest2.session_id)
        self.assertEqual(manifest.revision, manifest2.revision)
        self.assertEqual(manifest.checksum, manifest2.checksum)


class TestCheckpointManager(unittest.TestCase):
    manager: Any
    tmpdir: Any

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.manager = CheckpointManager(self.tmpdir)

    def test_save_and_load(self):
        identity = make_identity()
        events = make_events(3)
        manifest = SessionManifest.from_session(
            identity=identity,
            state=SessionState.READY,
            revision=Revision(3),
            events=events,
            kv_boundary=100,
        )

        self.manager.save("sess_test", manifest, events)
        self.assertTrue(self.manager.exists("sess_test"))

        loaded_manifest, loaded_events = self.manager.load("sess_test")
        self.assertEqual(loaded_manifest.session_id, "sess_test")
        self.assertEqual(loaded_manifest.revision, 3)
        self.assertEqual(len(loaded_events), 3)
        self.assertEqual(loaded_events[0].event_id, "evt_0")

    def test_load_with_identity_check(self):
        identity = make_identity()
        events = make_events(2)
        manifest = SessionManifest.from_session(
            identity=identity,
            state=SessionState.READY,
            revision=Revision(2),
            events=events,
            kv_boundary=50,
        )
        self.manager.save("sess_test", manifest, events)

        # Should succeed with matching identity
        # Should fail with different identity (different model_hash changes fingerprint)
        other_identity = SessionIdentity(
            session_id="sess_test",
            schema_version="1",
            model_hash="different_model",
            tokenizer_hash="t1",
            template_id="qwen3",
            system_instruction_hash="s1",
            tool_registry_hash="tr1",
            kv_format="kv1",
            context_capacity=4096,
        )
        with self.assertRaises(InvalidStateError):
            self.manager.load("sess_test", expected_identity=other_identity)

    def test_load_nonexistent(self):
        with self.assertRaises(InvalidStateError):
            self.manager.load("nonexistent")

    def test_delete(self):
        identity = make_identity()
        events = make_events(1)
        manifest = SessionManifest.from_session(
            identity=identity,
            state=SessionState.READY,
            revision=Revision(1),
            events=events,
            kv_boundary=10,
        )
        self.manager.save("sess_test", manifest, events)
        self.assertTrue(self.manager.exists("sess_test"))

        self.manager.delete("sess_test")
        self.assertFalse(self.manager.exists("sess_test"))

    def test_corrupted_checkpoint_rejected(self):
        identity = make_identity()
        events = make_events(2)
        manifest = SessionManifest.from_session(
            identity=identity,
            state=SessionState.READY,
            revision=Revision(2),
            events=events,
            kv_boundary=50,
        )
        self.manager.save("sess_test", manifest, events)

        # Corrupt the checkpoint file
        import json

        path = f"{self.tmpdir}/sess_test.json"
        with open(path) as f:
            data = json.load(f)
        data["manifest"]["checksum"] = "corrupted"
        with open(path, "w") as f:
            json.dump(data, f)

        with self.assertRaises(InvalidStateError):
            self.manager.load("sess_test")

    def test_missing_fields_rejected(self):
        """Checkpoint file missing 'manifest' or 'events' is rejected."""
        import json

        path = f"{self.tmpdir}/sess_test.json"
        with open(path, "w") as f:
            json.dump({"other": "data"}, f)

        with self.assertRaises(InvalidStateError):
            self.manager.load("sess_test")

    def test_events_checksum_mismatch_rejected(self):
        """Tampered events data is rejected by events checksum verification."""
        import json

        identity = make_identity()
        events = make_events(2)
        manifest = SessionManifest.from_session(
            identity=identity,
            state=SessionState.READY,
            revision=Revision(2),
            events=events,
            kv_boundary=50,
        )
        self.manager.save("sess_test", manifest, events)

        # Tamper with events data (change content without updating checksum)
        path = f"{self.tmpdir}/sess_test.json"
        with open(path) as f:
            data = json.load(f)
        data["events"][0]["content"]["text"] = "tampered"
        with open(path, "w") as f:
            json.dump(data, f)

        with self.assertRaises(InvalidStateError):
            self.manager.load("sess_test")


if __name__ == "__main__":
    unittest.main()
