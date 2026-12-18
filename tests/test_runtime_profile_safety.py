#!/usr/bin/env python3
"""Tests for runtime_profile_safety.py deterministic safety state machine."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from runtime_profile_safety import (
    SCHEMA,
    SafetyPolicyError,
    begin_session,
    end_session,
    initial_state,
    load_state,
    mark_success,
    propose_profile,
    report_failure,
    save_state,
    validate_state,
)


def _state(**overrides):
    base = initial_state()
    base.update(overrides)
    return base


class TestInitialState:
    def test_initial_state_schema(self):
        state = initial_state()
        assert state["schema"] == SCHEMA
        assert state["active_profile_id"] is None
        assert state["active_score"] is None
        assert state["last_known_good_profile_id"] is None
        assert state["last_known_good_score"] is None
        assert state["cooldown_until"] == 0.0
        assert state["cooldown_seconds"] == 0.0
        assert state["active_sessions"] == []
        assert state["rollback_pending"] is False

    def test_initial_state_valid(self):
        validate_state(initial_state())


class TestValidateState:
    def test_invalid_schema(self):
        state = _state(schema="wrong")
        with pytest.raises(SafetyPolicyError, match="safety_state_schema_invalid"):
            validate_state(state)

    def test_missing_field(self):
        state = _state()
        del state["active_profile_id"]
        with pytest.raises(SafetyPolicyError, match="safety_state_field_missing"):
            validate_state(state)

    def test_invalid_profile_id_empty(self):
        state = _state(active_profile_id="")
        with pytest.raises(SafetyPolicyError, match="safety_profile_id_invalid"):
            validate_state(state)

    def test_invalid_profile_id_non_string(self):
        state = _state(active_profile_id=123)
        with pytest.raises(SafetyPolicyError, match="safety_profile_id_invalid"):
            validate_state(state)

    def test_invalid_numeric_state(self):
        state = _state(active_score="not_a_number")
        with pytest.raises(SafetyPolicyError, match="safety_numeric_state_invalid"):
            validate_state(state)

    def test_invalid_numeric_state_bool(self):
        state = _state(active_score=True)
        with pytest.raises(SafetyPolicyError, match="safety_numeric_state_invalid"):
            validate_state(state)

    def test_invalid_cooldown_state(self):
        state = _state(cooldown_until=None)
        with pytest.raises(SafetyPolicyError, match="safety_cooldown_state_invalid"):
            validate_state(state)

    def test_negative_cooldown(self):
        state = _state(cooldown_until=-1.0)
        with pytest.raises(SafetyPolicyError, match="safety_cooldown_state_invalid"):
            validate_state(state)

    def test_invalid_session_state(self):
        state = _state(active_sessions=["", "valid"])
        with pytest.raises(SafetyPolicyError, match="safety_session_state_invalid"):
            validate_state(state)

    def test_duplicate_sessions(self):
        state = _state(active_sessions=["a", "a"])
        with pytest.raises(SafetyPolicyError, match="safety_session_state_invalid"):
            validate_state(state)

    def test_invalid_rollback_state(self):
        state = _state(rollback_pending="not_a_bool")
        with pytest.raises(SafetyPolicyError, match="safety_rollback_state_invalid"):
            validate_state(state)


class TestProposeProfile:
    def test_propose_new_profile(self):
        state = _state()
        updated, event = propose_profile(
            state, "profile-1", 100.0, now=0.0, cooldown_seconds=300, hysteresis_fraction=0.05
        )
        assert event["status"] == "accepted"
        assert updated["active_profile_id"] == "profile-1"
        assert updated["active_score"] == 100.0
        assert updated["cooldown_until"] == 300.0

    def test_propose_same_profile_unchanged(self):
        state = _state(active_profile_id="profile-1", active_score=100.0)
        _, event = propose_profile(
            state, "profile-1", 100.0, now=0.0, cooldown_seconds=300, hysteresis_fraction=0.05
        )
        assert event["status"] == "unchanged"
        assert event["reason"] == "already_active"

    def test_propose_deferred_in_flight(self):
        state = _state(active_sessions=["session-1"])
        _, event = propose_profile(
            state, "profile-1", 100.0, now=0.0, cooldown_seconds=300, hysteresis_fraction=0.05
        )
        assert event["status"] == "deferred"
        assert event["reason"] == "in_flight_sessions"

    def test_propose_deferred_cooldown(self):
        state = _state(cooldown_until=100.0)
        _, event = propose_profile(
            state, "profile-1", 100.0, now=50.0, cooldown_seconds=300, hysteresis_fraction=0.05
        )
        assert event["status"] == "deferred"
        assert event["reason"] == "cooldown"

    def test_propose_rejected_hysteresis(self):
        state = _state(active_profile_id="profile-1", active_score=100.0)
        _, event = propose_profile(
            state, "profile-2", 102.0, now=0.0, cooldown_seconds=300, hysteresis_fraction=0.05
        )
        assert event["status"] == "rejected"
        assert event["reason"] == "hysteresis_threshold_not_met"

    def test_propose_accepted_improvement(self):
        state = _state(active_profile_id="profile-1", active_score=100.0)
        updated, event = propose_profile(
            state, "profile-2", 110.0, now=0.0, cooldown_seconds=300, hysteresis_fraction=0.05
        )
        assert event["status"] == "accepted"
        assert updated["active_profile_id"] == "profile-2"
        assert updated["last_known_good_profile_id"] == "profile-1"

    def test_propose_empty_profile_id(self):
        state = _state()
        with pytest.raises(SafetyPolicyError, match="proposed_profile_id_required"):
            propose_profile(
                state, "", 100.0, now=0.0, cooldown_seconds=300, hysteresis_fraction=0.05
            )

    def test_propose_negative_score(self):
        state = _state()
        with pytest.raises(SafetyPolicyError, match="transition_policy_value_out_of_range"):
            propose_profile(
                state, "profile-1", -1.0, now=0.0, cooldown_seconds=300, hysteresis_fraction=0.05
            )

    def test_propose_invalid_hysteresis(self):
        state = _state()
        with pytest.raises(SafetyPolicyError, match="transition_policy_value_out_of_range"):
            propose_profile(
                state, "profile-1", 100.0, now=0.0, cooldown_seconds=300, hysteresis_fraction=1.0
            )


class TestBeginSession:
    def test_begin_session(self):
        state = _state()
        updated, event = begin_session(state, "session-1")
        assert event["status"] == "started"
        assert event["active_sessions"] == 1
        assert "session-1" in updated["active_sessions"]

    def test_begin_duplicate_session(self):
        state = _state(active_sessions=["session-1"])
        with pytest.raises(SafetyPolicyError, match="session_already_active"):
            begin_session(state, "session-1")

    def test_begin_empty_session_id(self):
        state = _state()
        with pytest.raises(SafetyPolicyError, match="session_id_required"):
            begin_session(state, "")


class TestEndSession:
    def test_end_session(self):
        state = _state(active_sessions=["session-1"])
        updated, event = end_session(state, "session-1")
        assert event["status"] == "ended"
        assert event["active_sessions"] == 0
        assert "session-1" not in updated["active_sessions"]

    def test_end_not_active_session(self):
        state = _state()
        with pytest.raises(SafetyPolicyError, match="session_not_active"):
            end_session(state, "session-1")

    def test_end_triggers_rollback_when_idle(self):
        state = _state(
            active_sessions=["session-1"],
            rollback_pending=True,
            last_known_good_profile_id="profile-1",
            last_known_good_score=100.0,
        )
        updated, event = end_session(state, "session-1", now=0.0)
        assert "rollback" in event
        assert event["rollback"]["status"] == "rolled_back"
        assert updated["active_profile_id"] == "profile-1"


class TestReportFailure:
    def test_report_failure_rollback(self):
        state = _state(
            active_profile_id="profile-1",
            last_known_good_profile_id="profile-2",
            last_known_good_score=100.0,
        )
        updated, event = report_failure(state, now=0.0)
        assert event["status"] == "rolled_back"
        assert updated["active_profile_id"] == "profile-2"
        assert updated["active_score"] == 100.0

    def test_report_failure_no_last_known_good(self):
        state = _state(active_profile_id="profile-1")
        updated, event = report_failure(state, now=0.0)
        assert event["status"] == "unavailable"
        assert event["reason"] == "last_known_good_missing"
        assert updated["active_profile_id"] is None

    def test_report_failure_deferred_in_flight(self):
        state = _state(
            active_sessions=["session-1"],
            last_known_good_profile_id="profile-2",
        )
        updated, event = report_failure(state, now=0.0)
        assert event["status"] == "deferred"
        assert event["reason"] == "in_flight_sessions"
        assert updated["rollback_pending"] is True


class TestMarkSuccess:
    def test_mark_success(self):
        state = _state(active_profile_id="profile-1", active_score=100.0)
        updated = mark_success(state)
        assert updated["last_known_good_profile_id"] == "profile-1"
        assert updated["last_known_good_score"] == 100.0
        assert updated["rollback_pending"] is False

    def test_mark_success_no_active(self):
        state = _state()
        with pytest.raises(SafetyPolicyError, match="successful_profile_missing"):
            mark_success(state)


class TestSaveLoadState:
    def test_save_and_load(self, tmp_path):
        path = tmp_path / "state.json"
        state = _state(active_profile_id="profile-1", active_score=100.0)
        save_state(path, state)
        loaded = load_state(path)
        assert loaded == state

    def test_load_invalid_json(self, tmp_path):
        path = tmp_path / "state.json"
        path.write_text("not json")
        with pytest.raises(SafetyPolicyError, match="safety_state_read_failed"):
            load_state(path)

    def test_load_non_object(self, tmp_path):
        path = tmp_path / "state.json"
        path.write_text("[1,2,3]")
        with pytest.raises(SafetyPolicyError, match="safety_state_must_be_object"):
            load_state(path)

    def test_load_invalid_state(self, tmp_path):
        path = tmp_path / "state.json"
        path.write_text(json.dumps({"schema": "wrong"}))
        with pytest.raises(SafetyPolicyError, match="safety_state_schema_invalid"):
            load_state(path)
