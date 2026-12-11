#!/usr/bin/env python3
"""Deterministic safety policy for runtime profile changes and rollback."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

SCHEMA = "llm.asm.runtime-profile-safety-state-v1"


class SafetyPolicyError(ValueError):
    """Raised when safety state or a requested transition is invalid."""


def initial_state() -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "active_profile_id": None,
        "active_score": None,
        "last_known_good_profile_id": None,
        "last_known_good_score": None,
        "cooldown_until": 0.0,
        "cooldown_seconds": 0.0,
        "active_sessions": [],
        "rollback_pending": False,
    }


def validate_state(state: dict[str, Any]) -> None:
    if state.get("schema") != SCHEMA:
        raise SafetyPolicyError("safety_state_schema_invalid")
    required = {
        "active_profile_id",
        "active_score",
        "last_known_good_profile_id",
        "last_known_good_score",
        "cooldown_until",
        "cooldown_seconds",
        "active_sessions",
        "rollback_pending",
    }
    if not required.issubset(state):
        raise SafetyPolicyError("safety_state_field_missing")
    for key in ("active_profile_id", "last_known_good_profile_id"):
        value = state.get(key)
        if value is not None and (not isinstance(value, str) or not value):
            raise SafetyPolicyError("safety_profile_id_invalid")
    for key in (
        "active_score",
        "last_known_good_score",
        "cooldown_until",
        "cooldown_seconds",
    ):
        value = state.get(key)
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise SafetyPolicyError("safety_numeric_state_invalid")
    if state["cooldown_until"] is None or state["cooldown_seconds"] is None:
        raise SafetyPolicyError("safety_cooldown_state_invalid")
    if state["cooldown_until"] < 0 or state["cooldown_seconds"] < 0:
        raise SafetyPolicyError("safety_cooldown_state_invalid")
    sessions = state.get("active_sessions")
    if (
        not isinstance(sessions, list)
        or any(not isinstance(item, str) or not item for item in sessions)
        or len(sessions) != len(set(sessions))
    ):
        raise SafetyPolicyError("safety_session_state_invalid")
    if not isinstance(state.get("rollback_pending"), bool):
        raise SafetyPolicyError("safety_rollback_state_invalid")


def propose_profile(
    state: dict[str, Any],
    profile_id: str,
    score: float,
    *,
    now: float,
    cooldown_seconds: float,
    hysteresis_fraction: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Accept only stable, improved, idle transitions outside cooldown."""
    validate_state(state)
    if not profile_id:
        raise SafetyPolicyError("proposed_profile_id_required")
    if any(
        isinstance(item, bool)
        or not isinstance(item, (int, float))
        or not math.isfinite(item)
        for item in (score, now, cooldown_seconds, hysteresis_fraction)
    ):
        raise SafetyPolicyError("transition_numeric_value_invalid")
    if score < 0 or cooldown_seconds < 0 or not 0 <= hysteresis_fraction < 1:
        raise SafetyPolicyError("transition_policy_value_out_of_range")
    if profile_id == state["active_profile_id"]:
        return dict(state), {"status": "unchanged", "reason": "already_active"}
    if state["active_sessions"]:
        return dict(state), {"status": "deferred", "reason": "in_flight_sessions"}
    if now < state["cooldown_until"]:
        return dict(state), {"status": "deferred", "reason": "cooldown"}
    active_score = state["active_score"]
    if active_score is not None and score < active_score * (1.0 + hysteresis_fraction):
        return dict(state), {
            "status": "rejected",
            "reason": "hysteresis_threshold_not_met",
        }

    updated = dict(state)
    updated["last_known_good_profile_id"] = (
        state["active_profile_id"] or state["last_known_good_profile_id"]
    )
    updated["last_known_good_score"] = (
        active_score if active_score is not None else state["last_known_good_score"]
    )
    updated["active_profile_id"] = profile_id
    updated["active_score"] = score
    updated["cooldown_until"] = now + cooldown_seconds
    updated["cooldown_seconds"] = cooldown_seconds
    return updated, {
        "status": "accepted",
        "reason": "hysteresis_and_safety_gates_passed",
    }


def begin_session(
    state: dict[str, Any], session_id: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    validate_state(state)
    if not session_id:
        raise SafetyPolicyError("session_id_required")
    if session_id in state["active_sessions"]:
        raise SafetyPolicyError("session_already_active")
    updated = dict(state)
    updated["active_sessions"] = [*state["active_sessions"], session_id]
    return updated, {
        "status": "started",
        "active_sessions": len(updated["active_sessions"]),
    }


def end_session(
    state: dict[str, Any], session_id: str, *, now: float = 0.0
) -> tuple[dict[str, Any], dict[str, Any]]:
    validate_state(state)
    if session_id not in state["active_sessions"]:
        raise SafetyPolicyError("session_not_active")
    updated = dict(state)
    updated["active_sessions"] = [
        item for item in state["active_sessions"] if item != session_id
    ]
    event: dict[str, Any] = {
        "status": "ended",
        "active_sessions": len(updated["active_sessions"]),
    }
    if not updated["active_sessions"] and updated["rollback_pending"]:
        updated, rollback_event = report_failure(updated, now=now)
        event["rollback"] = rollback_event
    return updated, event


def report_failure(
    state: dict[str, Any], *, now: float = 0.0
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Roll back immediately when idle, otherwise defer until sessions drain."""
    validate_state(state)
    target = state["last_known_good_profile_id"]
    if target is None:
        updated = dict(state)
        updated["active_profile_id"] = None
        updated["active_score"] = None
        updated["rollback_pending"] = False
        return updated, {"status": "unavailable", "reason": "last_known_good_missing"}
    updated = dict(state)
    if state["active_sessions"]:
        updated["rollback_pending"] = True
        return updated, {
            "status": "deferred",
            "reason": "in_flight_sessions",
            "target_profile_id": target,
        }
    updated["active_profile_id"] = target
    updated["active_score"] = state["last_known_good_score"]
    updated["rollback_pending"] = False
    updated["cooldown_until"] = now + state["cooldown_seconds"]
    return updated, {"status": "rolled_back", "target_profile_id": target}


def mark_success(state: dict[str, Any]) -> dict[str, Any]:
    """Promote the active profile to last-known-good after a successful run."""
    validate_state(state)
    if state["active_profile_id"] is None:
        raise SafetyPolicyError("successful_profile_missing")
    updated = dict(state)
    updated["last_known_good_profile_id"] = state["active_profile_id"]
    updated["last_known_good_score"] = state["active_score"]
    updated["rollback_pending"] = False
    return updated


def save_state(path: Path, state: dict[str, Any]) -> None:
    """Atomically persist state; callers must serialize concurrent writers."""
    validate_state(state)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(
                state,
                stream,
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def load_state(path: Path) -> dict[str, Any]:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SafetyPolicyError("safety_state_read_failed") from exc
    if not isinstance(state, dict):
        raise SafetyPolicyError("safety_state_must_be_object")
    validate_state(state)
    return state
