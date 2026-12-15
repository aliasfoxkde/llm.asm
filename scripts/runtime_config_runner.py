#!/usr/bin/env python3
"""Apply a provenance-checked Automatic recommendation to the Qwen3 CLI runtime."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from runtime_config_cli import (
    combine_calibrations,
    file_sha256,
    read_json,
    recommend_profile,
    validate_config,
)
from runtime_config_live import LiveCheckError, check_live_cpu, check_live_gpu
from runtime_profile_safety import (
    SafetyPolicyError,
    begin_session,
    end_session,
    initial_state,
    load_state,
    mark_success,
    propose_profile,
    report_failure,
    save_state,
)


class ApplyError(ValueError):
    """Raised when an Automatic profile cannot be safely applied."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise ApplyError(code)


def _selected_calibration(
    recommendation: dict[str, Any], calibration: dict[str, Any]
) -> dict[str, Any]:
    profile = recommendation.get("selected_profile")
    _require(isinstance(profile, dict), "recommendation_profile_missing")
    index = profile.get("candidate_index")  # type: ignore[union-attr]
    candidates = calibration.get("candidates")
    _require(
        isinstance(index, int) and not isinstance(index, bool),
        "recommendation_candidate_index_invalid",
    )
    _require(
        isinstance(candidates, list) and 0 <= index < len(candidates),
        "recommendation_candidate_not_found",
    )
    candidate = candidates[index]  # type: ignore[index]
    _require(isinstance(candidate, dict), "calibration_candidate_invalid")
    _require(candidate.get("backend") == profile.get("backend"), "recommendation_backend_mismatch")  # type: ignore[union-attr]
    _require(
        candidate.get("device_uuid") == profile.get("device_uuid"),  # type: ignore[union-attr]
        "recommendation_device_mismatch",
    )
    _require(candidate.get("threads") == profile.get("threads"), "recommendation_threads_mismatch")  # type: ignore[union-attr]
    _require(
        candidate.get("balanced_score") == profile.get("balanced_score"),  # type: ignore[union-attr]
        "recommendation_score_mismatch",
    )
    return candidate  # type: ignore[no-any-return]


def _profile_identity(
    recommendation: dict[str, Any], candidate: dict[str, Any], hardware_sha: str, model_sha: str
) -> str:
    profile = recommendation["selected_profile"]
    material = {
        "calibration_sha256": recommendation["calibration_sha256"],
        "source_calibration_sha256": candidate.get(
            "_source_calibration_sha256", recommendation["calibration_sha256"]
        ),
        "candidate_index": candidate.get("_source_candidate_index", profile["candidate_index"]),
        "hardware_sha256": hardware_sha,
        "model_sha256": model_sha,
        "backend": profile["backend"],
        "device_uuid": profile.get("device_uuid"),
        "threads": profile["threads"],
    }
    encoded = json.dumps(
        material, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def prepare_launch(
    *,
    recommendation: dict[str, Any],
    calibration: dict[str, Any],
    calibration_sha256: str,
    hardware_doc: dict[str, Any],
    model_doc: dict[str, Any],
    physical_gates: dict[str, bool],
    runtime_binary: Path,
    prompt: str,
    verified_model_sha256: str | None,
) -> dict[str, Any]:
    """Revalidate recommendation provenance and construct a deterministic argv/env plan."""
    _require(
        recommendation.get("schema") == "llm.asm.automatic-recommendation-v1",
        "recommendation_schema_invalid",
    )
    _require(recommendation.get("status") == "selected", "recommendation_has_no_selected_profile")
    _require(recommendation.get("mode") == "automatic", "recommendation_mode_invalid")
    _require(
        recommendation.get("application") == "not_applied",
        "recommendation_application_state_invalid",
    )
    _require(
        recommendation.get("calibration_sha256") == calibration_sha256,
        "recommendation_calibration_digest_mismatch",
    )
    _require(
        recommendation.get("hardware_sha256")
        == hardware_doc.get("fingerprints", {}).get("hardware_sha256"),
        "recommendation_hardware_mismatch",
    )
    _require(
        recommendation.get("model_sha256")
        == recommendation.get("suggested_config", {}).get("model", {}).get("sha256"),
        "recommendation_model_mismatch",
    )
    _require(
        runtime_binary.is_file() and os.access(runtime_binary, os.X_OK),
        "runtime_binary_missing_or_not_executable",
    )
    _require(isinstance(prompt, str) and prompt.strip(), "prompt_required")  # type: ignore[arg-type]

    profile = recommendation.get("selected_profile")
    config = recommendation.get("suggested_config")
    _require(
        isinstance(profile, dict) and isinstance(config, dict), "recommendation_payload_invalid"
    )
    candidate = _selected_calibration(recommendation, calibration)
    backend = profile.get("backend")  # type: ignore[union-attr]
    _require(backend in {"cpu", "cuda-volta", "cuda-sm80"}, "recommended_backend_unsupported")
    selected_binary_key = (
        "_source_cpu_binary_sha256" if backend == "cpu" else "_source_gpu_binary_sha256"
    )
    expected_binary_sha = candidate.get(
        selected_binary_key,
        calibration.get("cpu_binary_sha256" if backend == "cpu" else "gpu_binary_sha256"),
    )
    actual_binary_sha = file_sha256(runtime_binary)
    _require(
        isinstance(expected_binary_sha, str) and actual_binary_sha == expected_binary_sha,
        "runtime_binary_sha256_mismatch",
    )

    hardware_sha = hardware_doc.get("fingerprints", {}).get("hardware_sha256")
    model_sha = config.get("model", {}).get("sha256")  # type: ignore[union-attr]
    _require(
        isinstance(hardware_sha, str) and isinstance(model_sha, str),
        "recommendation_fingerprint_missing",
    )
    _require(
        profile.get("profile_id")  # type: ignore[union-attr]
        == _profile_identity(recommendation, candidate, hardware_sha, model_sha),
        "recommendation_profile_id_mismatch",
    )
    _require(verified_model_sha256 == model_sha, "model_file_sha256_mismatch")

    backend_name = profile["backend"]  # type: ignore[index]
    device_uuid = profile.get("device_uuid")  # type: ignore[union-attr]
    visible = [device_uuid] if backend_name != "cpu" else None
    preflight = validate_config(
        config, hardware_doc, model_doc, physical_gates, verified_model_sha256, visible
    )
    _require(
        preflight.get("status") == "eligible",
        "runtime_preflight_rejected:" + ",".join(preflight.get("rejection_reasons", [])),
    )
    cpu_binary_sha = (
        actual_binary_sha if backend_name == "cpu" else calibration.get("cpu_binary_sha256")
    )
    gpu_binary_sha = (
        actual_binary_sha if backend_name != "cpu" else calibration.get("gpu_binary_sha256")
    )
    replay = recommend_profile(
        config=config,
        calibration=calibration,
        hardware_doc=hardware_doc,
        model_doc=model_doc,
        physical_gates=physical_gates,
        verified_model_sha256=verified_model_sha256,
        cpu_binary_sha256=cpu_binary_sha,
        gpu_binary_sha256=gpu_binary_sha,
        visible_gpu_uuids=visible,
        calibration_sha256=calibration_sha256,
    )
    _require(replay.get("selected_profile") == profile, "recommendation_profile_replay_mismatch")
    _require(replay.get("suggested_config") == config, "recommendation_config_replay_mismatch")

    model_path = Path(config["model"]["path"]).resolve()  # type: ignore[index]
    runtime = config["runtime"]  # type: ignore[index]
    sampling = config["sampling"]  # type: ignore[index]
    argv = [
        str(runtime_binary.resolve()),
        "-m",
        str(model_path),
        "-t",
        str(runtime["threads"]),
        "-c",
        str(runtime["context_tokens"]),
        "-n",
        str(runtime["max_new_tokens"]),
        "--temp",
        str(sampling["temperature"]),
        "--topp",
        str(sampling["top_p"]),
        "--seed",
        str(sampling["seed"]),
        "-p",
        prompt,
    ]
    if sampling["think"]:
        argv.append("--think")
    child_environment = dict(os.environ)
    child_environment["CUDA_VISIBLE_DEVICES"] = "" if backend_name == "cpu" else device_uuid
    child_environment["OMP_NUM_THREADS"] = str(runtime["threads"])
    return {
        "status": "planned",
        "application": "not_applied",
        "profile_id": profile["profile_id"],  # type: ignore[index]
        "backend": backend_name,
        "device_uuid": device_uuid,
        "selection_reasons": recommendation.get("decision_reasons", []),
        "threads": runtime["threads"],
        "model_sha256": model_sha,
        "runtime_binary_sha256": actual_binary_sha,
        "argv": argv,
        "shell_command_preview": shlex.join(argv),
        "environment": {
            "CUDA_VISIBLE_DEVICES": child_environment["CUDA_VISIBLE_DEVICES"],
            "OMP_NUM_THREADS": child_environment["OMP_NUM_THREADS"],
        },
        "preflight": preflight,
        "_child_environment": child_environment,
    }


def _live_cpu_check(hardware_doc: dict[str, Any], threads: int) -> None:
    try:
        check_live_cpu(hardware_doc, threads)
    except LiveCheckError as exc:
        raise ApplyError(str(exc)) from exc


def _live_gpu_check(
    hardware_doc: dict[str, Any], backend: str, device_uuid: str, expected_power_limit: float | None
) -> None:
    _require(expected_power_limit is not None, "gpu_expected_power_limit_required")
    try:
        check_live_gpu(hardware_doc, backend, device_uuid, expected_power_limit)
    except LiveCheckError as exc:
        raise ApplyError(str(exc)) from exc


@contextmanager
def _profile_safety_lock(path: Path) -> Iterator[None]:
    lock_path = path.with_name(path.name + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def _safety_start(
    path: Path,
    profile_id: str,
    score: float,
    now: float,
    cooldown: float,
    hysteresis: float,
    session_id: str,
) -> None:
    with _profile_safety_lock(path):
        state = load_state(path) if path.exists() else initial_state()
        state, decision = propose_profile(
            state,
            profile_id,
            score,
            now=now,
            cooldown_seconds=cooldown,
            hysteresis_fraction=hysteresis,
        )
        if decision["status"] not in {"accepted", "unchanged"}:
            raise ApplyError("profile_safety_" + decision["reason"])
        state, _ = begin_session(state, session_id)
        save_state(path, state)


def _safety_finish(path: Path, session_id: str, success: bool) -> None:
    with _profile_safety_lock(path):
        state = load_state(path)
        state, _ = end_session(state, session_id, now=time.time())
        if success:
            state = mark_success(state)
        else:
            state, _ = report_failure(state, now=time.time())
        save_state(path, state)


@contextmanager
def _gpu_lock(path: Path) -> Iterator[None]:
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ApplyError("gpu_lock_busy") from exc
        yield
    finally:
        os.close(descriptor)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Examples:\n"
            "  runtime_config_runner.py --recommendation recommendation.json --calibration calibration.json "
            "--hardware hardware.json --model-fingerprint model.json --runtime-binary ./build/asm-llm-safe "
            "--prompt 'What is 2 + 2?'\n"
            "  runtime_config_runner.py ... --execute"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--recommendation", required=True, type=Path)
    parser.add_argument(
        "--calibration",
        required=True,
        type=Path,
        action="append",
        help="calibration input used by recommend; repeat for combined captures",
    )
    parser.add_argument("--hardware", required=True, type=Path)
    parser.add_argument("--model-fingerprint", required=True, type=Path)
    parser.add_argument("--physical-gates", type=Path)
    parser.add_argument("--runtime-binary", required=True, type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--gpu-lock", type=Path)
    parser.add_argument("--expected-power-limit-watts", type=float)
    parser.add_argument(
        "--safety-state",
        type=Path,
        help="persist hysteresis/cooldown/session/rollback state for profile transitions",
    )
    parser.add_argument("--safety-cooldown-seconds", type=float, default=300)
    parser.add_argument("--safety-hysteresis-fraction", type=float, default=0.05)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="run after fresh live checks; default only prints a launch plan",
    )
    parser.add_argument("--timeout-seconds", type=float, default=300)
    args = parser.parse_args(argv)
    try:
        recommendation = read_json(args.recommendation)
        calibration_docs = [read_json(path) for path in args.calibration]
        hashes = [file_sha256(path) for path in args.calibration]
        calibration, calibration_sha = combine_calibrations(calibration_docs, hashes)
        hardware = read_json(args.hardware)
        model = read_json(args.model_fingerprint)
        gates = read_json(args.physical_gates) if args.physical_gates else {}
        if any(not isinstance(value, bool) for value in gates.values()):
            raise ApplyError("physical_gate_values_must_be_boolean")
        config = recommendation.get("suggested_config")
        if not isinstance(config, dict):
            raise ApplyError("recommendation_config_missing")
        model_path = Path(config.get("model", {}).get("path", ""))
        if not model_path.is_absolute():
            model_path = Path.cwd() / model_path
        model_sha = file_sha256(model_path) if model_path.is_file() else None
        plan = prepare_launch(
            recommendation=recommendation,
            calibration=calibration,
            calibration_sha256=calibration_sha,
            hardware_doc=hardware,
            model_doc=model,
            physical_gates=gates,
            runtime_binary=args.runtime_binary,
            prompt=args.prompt,
            verified_model_sha256=model_sha,
        )
        child_environment = plan.pop("_child_environment")
        if not args.execute:
            plan["live_preflight"] = "not_run_plan_only"
            print(json.dumps(plan, indent=2, sort_keys=True))
            return 0
        _require(0 < args.timeout_seconds <= 3600, "timeout_out_of_range")
        _require(args.safety_cooldown_seconds >= 0, "safety_cooldown_out_of_range")
        _require(0 <= args.safety_hysteresis_fraction < 1, "safety_hysteresis_out_of_range")
        profile = recommendation["selected_profile"]
        safety_session_id = str(uuid.uuid4())

        def run_with_safety() -> subprocess.CompletedProcess[str]:
            if args.safety_state is not None:
                score = profile.get("balanced_score")
                _require(
                    isinstance(score, (int, float)) and not isinstance(score, bool),
                    "safety_profile_score_missing",
                )
                try:
                    _safety_start(
                        args.safety_state,
                        profile["profile_id"],
                        float(score),
                        time.time(),
                        args.safety_cooldown_seconds,
                        args.safety_hysteresis_fraction,
                        safety_session_id,
                    )
                except SafetyPolicyError as exc:
                    raise ApplyError(str(exc)) from exc
            try:
                process = subprocess.run(
                    plan["argv"],
                    env=child_environment,
                    check=False,
                    timeout=args.timeout_seconds,
                    capture_output=True,
                    text=True,
                )
            except BaseException:
                if args.safety_state is not None:
                    _safety_finish(args.safety_state, safety_session_id, False)
                raise
            if args.safety_state is not None:
                _safety_finish(args.safety_state, safety_session_id, process.returncode == 0)
            return process

        if profile["backend"] == "cpu":
            _live_cpu_check(hardware, profile["threads"])
            process = run_with_safety()
        else:
            _require(args.gpu_lock is not None, "gpu_lock_path_required")
            with _gpu_lock(args.gpu_lock):
                _live_gpu_check(
                    hardware,
                    profile["backend"],
                    profile["device_uuid"],
                    args.expected_power_limit_watts,
                )
                process = run_with_safety()
        plan.update(
            {
                "status": "completed" if process.returncode == 0 else "runtime_failed",
                "application": "applied",
                "runtime_exit_code": process.returncode,
                "runtime_stdout": process.stdout,
                "runtime_stderr": process.stderr,
                "live_preflight": "passed",
                "safety_state": str(args.safety_state) if args.safety_state else "disabled",
            }
        )
        print(json.dumps(plan, indent=2, sort_keys=True))
        return process.returncode
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError, ValueError, KeyError) as exc:
        error = str(exc) or type(exc).__name__
        print(
            json.dumps(
                {"status": "rejected", "application": "not_applied", "error": error}, sort_keys=True
            ),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
