#!/usr/bin/env python3
"""Fault, oscillation, cooldown, session and rollback policy tests."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from runtime_profile_safety import (  # noqa: E402
    SafetyPolicyError,
    begin_session,
    end_session,
    initial_state,
    load_state,
    propose_profile,
    report_failure,
    save_state,
)


class RuntimeProfileSafetyTests(unittest.TestCase):
    def test_hysteresis_prevents_oscillation_near_threshold(self) -> None:
        state, event = propose_profile(
            initial_state(),
            "A",
            100.0,
            now=10,
            cooldown_seconds=0,
            hysteresis_fraction=0.05,
        )
        self.assertEqual(event["status"], "accepted")
        state, event = propose_profile(
            state, "B", 104.0, now=11, cooldown_seconds=0, hysteresis_fraction=0.05
        )
        self.assertEqual(event["reason"], "hysteresis_threshold_not_met")
        state, event = propose_profile(
            state, "B", 106.0, now=12, cooldown_seconds=0, hysteresis_fraction=0.05
        )
        self.assertEqual(event["status"], "accepted")
        state, event = propose_profile(
            state, "A", 103.0, now=13, cooldown_seconds=0, hysteresis_fraction=0.05
        )
        self.assertEqual(event["reason"], "hysteresis_threshold_not_met")

    def test_cooldown_blocks_profile_churn(self) -> None:
        state, _ = propose_profile(
            initial_state(),
            "A",
            10.0,
            now=100,
            cooldown_seconds=30,
            hysteresis_fraction=0.0,
        )
        unchanged, event = propose_profile(
            state, "B", 20.0, now=129, cooldown_seconds=30, hysteresis_fraction=0.0
        )
        self.assertEqual(event["reason"], "cooldown")
        self.assertEqual(unchanged, state)
        accepted, event = propose_profile(
            state, "B", 20.0, now=130, cooldown_seconds=30, hysteresis_fraction=0.0
        )
        self.assertEqual(event["status"], "accepted")
        self.assertEqual(accepted["last_known_good_profile_id"], "A")

    def test_inflight_session_defers_transition_and_rollback(self) -> None:
        state, _ = propose_profile(
            initial_state(),
            "A",
            10.0,
            now=1,
            cooldown_seconds=0,
            hysteresis_fraction=0.0,
        )
        state, _ = propose_profile(
            state, "B", 20.0, now=2, cooldown_seconds=0, hysteresis_fraction=0.0
        )
        state, _ = begin_session(state, "session-1")
        unchanged, event = propose_profile(
            state, "C", 30.0, now=3, cooldown_seconds=0, hysteresis_fraction=0.0
        )
        self.assertEqual(event["reason"], "in_flight_sessions")
        self.assertEqual(unchanged["active_profile_id"], "B")
        pending, event = report_failure(state)
        self.assertEqual(event["status"], "deferred")
        self.assertTrue(pending["rollback_pending"])
        rolled_back, event = end_session(pending, "session-1")
        self.assertEqual(event["rollback"]["status"], "rolled_back")
        self.assertEqual(rolled_back["active_profile_id"], "A")
        self.assertFalse(rolled_back["rollback_pending"])

    def test_immediate_rollback_uses_last_known_good(self) -> None:
        state, _ = propose_profile(
            initial_state(), "A", 10.0, now=1, cooldown_seconds=0, hysteresis_fraction=0
        )
        state, _ = propose_profile(
            state, "B", 20.0, now=2, cooldown_seconds=0, hysteresis_fraction=0
        )
        rolled_back, event = report_failure(state)
        self.assertEqual(event["status"], "rolled_back")
        self.assertEqual(rolled_back["active_profile_id"], "A")
        self.assertEqual(rolled_back["active_score"], 10.0)

    def test_missing_last_known_good_fails_safe(self) -> None:
        state, _ = propose_profile(
            initial_state(),
            "unproven",
            4.0,
            now=1,
            cooldown_seconds=0,
            hysteresis_fraction=0,
        )
        state, event = report_failure(state)
        self.assertEqual(event["status"], "unavailable")
        self.assertIsNone(state["active_profile_id"])

    def test_session_ids_are_unique_and_must_close(self) -> None:
        state, _ = begin_session(initial_state(), "s1")
        with self.assertRaisesRegex(SafetyPolicyError, "session_already_active"):
            begin_session(state, "s1")
        with self.assertRaisesRegex(SafetyPolicyError, "session_not_active"):
            end_session(state, "other")

    def test_state_roundtrip_is_atomic_and_validated(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "state.json"
            state, _ = propose_profile(
                initial_state(),
                "A",
                5,
                now=2,
                cooldown_seconds=1,
                hysteresis_fraction=0,
            )
            save_state(path, state)
            self.assertEqual(load_state(path), state)
            self.assertFalse(list(path.parent.glob(".state.json.*")))


if __name__ == "__main__":
    unittest.main()
