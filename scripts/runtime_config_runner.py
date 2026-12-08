#!/usr/bin/env python3
"""Apply a provenance-checked Automatic recommendation to the Qwen3 CLI runtime."""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from runtime_config_cli import (
    combine_calibrations,
    file_sha256,
    read_json,
    recommend_profile,
    validate_config,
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
    index = profile.get("candidate_index")
    candidates = calibration.get("candidates")
    _require(isinstance(index, int) and not isinstance(index, bool), "recommendation_candidate_index_invalid")
    _require(isinstance(candidates, list) and 0 <= index < len(candidates), "recommendation_candidate_not_found")
    candidate = candidates[index]
    _require(isinstance(candidate, dict), "calibration_candidate_invalid")
    _require(candidate.get("backend") == profile.get("backend"), "recommendation_backend_mismatch")
    _require(candidate.get("device_uuid") == profile.get("device_uuid"), "recommendation_device_mismatch")
    _require(candidate.get("threads") == profile.get("threads"), "recommendation_threads_mismatch")
    _require(candidate.get("balanced_score") == profile.get("balanced_score"), "recommendation_score_mismatch")
    return candidate


def _profile_identity(
    recommendation: dict[str, Any], candidate: dict[str, Any], hardware_sha: str, model_sha: str
) -> str:
    profile = recommendation["selected_profile"]
    material = {
        "calibration_sha256": recommendation["calibration_sha256"],
        "source_calibration_sha256": candidate.get("_source_calibration_sha256", recommendation["calibration_sha256"]),
        "candidate_index": candidate.get("_source_candidate_index", profile["candidate_index"]),
        "hardware_sha256": hardware_sha,
        "model_sha256": model_sha,
        "backend": profile["backend"],
        "device_uuid": profile.get("device_uuid"),
        "threads": profile["threads"],
    }
    encoded = json.dumps(material, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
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
    _require(recommendation.get("schema") == "llm.asm.automatic-recommendation-v1", "recommendation_schema_invalid")
    _require(recommendation.get("status") == "selected", "recommendation_has_no_selected_profile")
    _require(recommendation.get("mode") == "automatic", "recommendation_mode_invalid")
    _require(recommendation.get("application") == "not_applied", "recommendation_application_state_invalid")
    _require(recommendation.get("calibration_sha256") == calibration_sha256, "recommendation_calibration_digest_mismatch")
    _require(recommendation.get("hardware_sha256") == hardware_doc.get("fingerprints", {}).get("hardware_sha256"), "recommendation_hardware_mismatch")
    _require(recommendation.get("model_sha256") == recommendation.get("suggested_config", {}).get("model", {}).get("sha256"), "recommendation_model_mismatch")
    _require(runtime_binary.is_file() and os.access(runtime_binary, os.X_OK), "runtime_binary_missing_or_not_executable")
    _require(isinstance(prompt, str) and prompt.strip(), "prompt_required")

    profile = recommendation.get("selected_profile")
    config = recommendation.get("suggested_config")
    _require(isinstance(profile, dict) and isinstance(config, dict), "recommendation_payload_invalid")
    candidate = _selected_calibration(recommendation, calibration)
    backend = profile.get("backend")
    _require(backend in {"cpu", "cuda-volta", "cuda-sm80"}, "recommended_backend_unsupported")
    selected_binary_key = "_source_cpu_binary_sha256" if backend == "cpu" else "_source_gpu_binary_sha256"
    expected_binary_sha = candidate.get(selected_binary_key, calibration.get("cpu_binary_sha256" if backend == "cpu" else "gpu_binary_sha256"))
    actual_binary_sha = file_sha256(runtime_binary)
    _require(isinstance(expected_binary_sha, str) and actual_binary_sha == expected_binary_sha, "runtime_binary_sha256_mismatch")

    hardware_sha = hardware_doc.get("fingerprints", {}).get("hardware_sha256")
    model_sha = config.get("model", {}).get("sha256")
    _require(isinstance(hardware_sha, str) and isinstance(model_sha, str), "recommendation_fingerprint_missing")
    _require(profile.get("profile_id") == _profile_identity(recommendation, candidate, hardware_sha, model_sha), "recommendation_profile_id_mismatch")
    _require(verified_model_sha256 == model_sha, "model_file_sha256_mismatch")

    backend_name = profile["backend"]
    device_uuid = profile.get("device_uuid")
    visible = [device_uuid] if backend_name != "cpu" else None
    preflight = validate_config(config, hardware_doc, model_doc, physical_gates, verified_model_sha256, visible)
    _require(preflight.get("status") == "eligible", "runtime_preflight_rejected:" + ",".join(preflight.get("rejection_reasons", [])))
    cpu_binary_sha = actual_binary_sha if backend_name == "cpu" else calibration.get("cpu_binary_sha256")
    gpu_binary_sha = actual_binary_sha if backend_name != "cpu" else calibration.get("gpu_binary_sha256")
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

    model_path = Path(config["model"]["path"]).resolve()
    runtime = config["runtime"]
    sampling = config["sampling"]
    argv = [
        str(runtime_binary.resolve()), "-m", str(model_path),
        "-t", str(runtime["threads"]), "-c", str(runtime["context_tokens"]),
        "-n", str(runtime["max_new_tokens"]), "--temp", str(sampling["temperature"]),
        "--topp", str(sampling["top_p"]), "--seed", str(sampling["seed"]),
        "-p", prompt,
    ]
    if sampling["think"]:
        argv.append("--think")
    child_environment = dict(os.environ)
    child_environment["CUDA_VISIBLE_DEVICES"] = "" if backend_name == "cpu" else device_uuid
    child_environment["OMP_NUM_THREADS"] = str(runtime["threads"])
    return {
        "status": "planned",
        "application": "not_applied",
        "profile_id": profile["profile_id"],
        "backend": backend_name,
        "device_uuid": device_uuid,
        "selection_reasons": recommendation.get("decision_reasons", []),
        "threads": runtime["threads"],
        "model_sha256": model_sha,
        "runtime_binary_sha256": actual_binary_sha,
        "argv": argv,
        "shell_command_preview": shlex.join(argv),
        "environment": {"CUDA_VISIBLE_DEVICES": child_environment["CUDA_VISIBLE_DEVICES"], "OMP_NUM_THREADS": child_environment["OMP_NUM_THREADS"]},
        "preflight": preflight,
        "_child_environment": child_environment,
    }


def _live_cpu_check(hardware_doc: dict[str, Any], threads: int) -> None:
    cpu = hardware_doc["hardware"]["cpu"]
    _require(platform.machine() == hardware_doc.get("system", {}).get("architecture"), "live_cpu_architecture_mismatch")
    cpuinfo = Path("/proc/cpuinfo").read_text(errors="replace").lower()
    expected = str(cpu.get("model", "")).lower().replace("intel xeon", "xeon")
    actual_lines = [line.split(":", 1)[1].strip().lower() for line in cpuinfo.splitlines() if line.startswith("model name")]
    _require(bool(actual_lines), "live_cpu_model_unavailable")
    expected_tokens = [token for token in expected.replace("(r)", "").split() if token not in {"cpu", "processor"}]
    normalized_actual = actual_lines[0].replace("(r)", "")
    _require(all(token in normalized_actual for token in expected_tokens), "live_cpu_model_mismatch")
    flags_line = next((line.split(":", 1)[1].strip().lower() for line in cpuinfo.splitlines() if line.startswith("flags")), "")
    actual_flags = set(flags_line.split())
    isa_flags = {"SSE4.2": "sse4_2", "AVX2": "avx2", "FMA": "fma", "F16C": "f16c"}
    missing = [name for name in cpu.get("runtime_isa", []) if name in isa_flags and isa_flags[name] not in actual_flags]
    _require(not missing, "live_cpu_isa_mismatch:" + ",".join(missing))
    affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else set(range(os.cpu_count() or 1))
    _require(len(affinity) >= threads, "live_cpu_affinity_too_small")


def _live_gpu_check(
    hardware_doc: dict[str, Any], backend: str, device_uuid: str, expected_power_limit: float | None
) -> None:
    _require(expected_power_limit is not None, "gpu_expected_power_limit_required")
    result = subprocess.run(
        ["nvidia-smi", "-i", device_uuid, "--query-gpu=uuid,name,compute_cap,memory.total,memory.used,utilization.gpu,power.limit,driver_version", "--format=csv,noheader,nounits"],
        check=False, capture_output=True, text=True, timeout=10,
    )
    _require(result.returncode == 0, "nvidia_smi_gpu_query_failed")
    rows = list(csv.reader(result.stdout.splitlines(), skipinitialspace=True))
    _require(len(rows) == 1 and len(rows[0]) == 8, "nvidia_smi_gpu_query_unexpected_output")
    uuid, name, cc, total_mb, used_mb, utilization, power_limit, driver = rows[0]
    _require(uuid == device_uuid, "live_gpu_uuid_mismatch")
    expected = next((gpu for gpu in hardware_doc["hardware"]["gpus"] if gpu.get("uuid") == device_uuid), None)
    _require(isinstance(expected, dict), "gpu_missing_from_hardware_fingerprint")
    _require(name == expected.get("name"), "live_gpu_model_mismatch")
    _require(cc == expected.get("compute_capability"), "live_gpu_compute_capability_mismatch")
    backend_record_name = {"cuda-volta": "cuda-volta-qwen3", "cuda-sm80": "cuda"}.get(backend)
    _require(backend_record_name is not None, "live_gpu_backend_unsupported")
    backend_record = next((item for item in hardware_doc.get("execution_environment", {}).get("backends", []) if item.get("name") == backend_record_name), None)
    _require(isinstance(backend_record, dict) and backend_record.get("status") == "tested", "live_gpu_backend_not_validated")
    _require(driver == backend_record.get("driver_version"), "live_gpu_driver_mismatch")
    _require(abs(int(total_mb) * 1024 * 1024 - int(expected.get("vram_bytes", 0))) <= 0.02 * int(expected.get("vram_bytes", 0)), "live_gpu_memory_mismatch")
    _require(float(power_limit) == float(expected_power_limit), "live_gpu_power_limit_mismatch")
    _require(float(utilization) <= 5, "selected_gpu_not_idle")
    _require(int(used_mb) <= max(128, int(total_mb) // 100), "selected_gpu_memory_not_idle")
    processes = subprocess.run(
        ["nvidia-smi", "-i", device_uuid, "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        check=False, capture_output=True, text=True, timeout=10,
    )
    _require(processes.returncode == 0, "nvidia_smi_process_query_failed")
    _require(not any(line.strip() and line.split(",", 1)[0].strip() == device_uuid for line in processes.stdout.splitlines()), "selected_gpu_has_compute_process")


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
    parser.add_argument("--calibration", required=True, type=Path, action="append", help="calibration input used by recommend; repeat for combined captures")
    parser.add_argument("--hardware", required=True, type=Path)
    parser.add_argument("--model-fingerprint", required=True, type=Path)
    parser.add_argument("--physical-gates", type=Path)
    parser.add_argument("--runtime-binary", required=True, type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--gpu-lock", type=Path)
    parser.add_argument("--expected-power-limit-watts", type=float)
    parser.add_argument("--execute", action="store_true", help="run after fresh live checks; default only prints a launch plan")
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
        profile = recommendation["selected_profile"]
        if profile["backend"] == "cpu":
            _live_cpu_check(hardware, profile["threads"])
            process = subprocess.run(plan["argv"], env=child_environment, check=False, timeout=args.timeout_seconds, capture_output=True, text=True)
        else:
            _require(args.gpu_lock is not None, "gpu_lock_path_required")
            with _gpu_lock(args.gpu_lock):
                _live_gpu_check(hardware, profile["backend"], profile["device_uuid"], args.expected_power_limit_watts)
                process = subprocess.run(plan["argv"], env=child_environment, check=False, timeout=args.timeout_seconds, capture_output=True, text=True)
        plan.update({"status": "completed" if process.returncode == 0 else "runtime_failed", "application": "applied", "runtime_exit_code": process.returncode, "runtime_stdout": process.stdout, "runtime_stderr": process.stderr, "live_preflight": "passed"})
        print(json.dumps(plan, indent=2, sort_keys=True))
        return process.returncode
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError, ValueError, KeyError) as exc:
        error = str(exc) or type(exc).__name__
        print(json.dumps({"status": "rejected", "application": "not_applied", "error": error}, sort_keys=True), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
