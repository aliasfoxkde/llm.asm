#!/usr/bin/env python3
"""Read, validate, and dump versioned runtime configurations."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Any

from capability_filter import check_candidate
from migrate_runtime_config import validate_runtime_config

BACKENDS = {
    "cpu": ("cpu", None, None),
    "cuda-sm80": ("cuda", "8.0", "p0_10_rtx_runtime"),
    "cuda-volta": ("cuda-volta-qwen3", "7.0", "p0_7_gpu1_bounded"),
}


class RecommendationError(ValueError):
    """The saved calibration cannot be safely replayed for these inputs."""


def combine_calibrations(
    calibrations: list[dict[str, Any]], calibration_hashes: list[str]
) -> tuple[dict[str, Any], str]:
    """Combine measurements only when workload and model/hardware identities agree."""
    if not calibrations or len(calibrations) != len(calibration_hashes):
        raise RecommendationError("calibration_inputs_invalid")
    ordered = sorted(zip(calibrations, calibration_hashes, strict=True), key=lambda item: item[1])
    first = ordered[0][0]
    reference_probe = first.get("probe")
    if not isinstance(reference_probe, dict):
        raise RecommendationError("calibration_probe_invalid")
    probe_identity = {
        key: reference_probe.get(key)
        for key in ("prompt_token_ids", "context_tokens", "max_new_tokens")
    }
    for calibration, digest in ordered:
        if not isinstance(digest, str) or len(digest) != 64:
            raise RecommendationError("calibration_sha256_invalid")
        if (
            calibration.get("schema") != "llm.asm.first-run-calibration-v1"
            or calibration.get("status") != "complete"
        ):
            raise RecommendationError("calibration_format_or_status_invalid")
        if any(
            calibration.get(key) != first.get(key)
            for key in ("hardware_sha256", "model_file_sha256", "model_fingerprint_sha256")
        ):
            raise RecommendationError("calibration_identity_mismatch_across_inputs")
        probe = calibration.get("probe")
        if not isinstance(probe, dict) or any(
            probe.get(key) != value for key, value in probe_identity.items()
        ):
            raise RecommendationError("calibration_probe_mismatch_across_inputs")

    combined: dict[str, Any] = {
        "schema": "llm.asm.first-run-calibration-v1",
        "status": "complete",
        "hardware_sha256": first.get("hardware_sha256"),
        "model_file_sha256": first.get("model_file_sha256"),
        "model_fingerprint_sha256": first.get("model_fingerprint_sha256"),
        "probe": reference_probe,
        "candidates": [],
        "source_calibration_sha256s": [digest for _, digest in ordered],
    }
    for calibration, digest in ordered:
        candidates = calibration.get("candidates")
        if not isinstance(candidates, list):
            raise RecommendationError("calibration_candidates_missing")
        for candidate_index, candidate in enumerate(candidates):
            if not isinstance(candidate, dict):
                combined["candidates"].append(candidate)
                continue
            copied = copy.deepcopy(candidate)
            copied.setdefault("_source_calibration_sha256", digest)
            copied.setdefault("_source_candidate_index", candidate_index)
            copied.setdefault("_source_cpu_binary_sha256", calibration.get("cpu_binary_sha256"))
            copied.setdefault("_source_gpu_binary_sha256", calibration.get("gpu_binary_sha256"))
            copied.setdefault(
                "_source_cross_backend_token_parity", calibration.get("cross_backend_token_parity")
            )
            copied.setdefault(
                "_source_cpu_affinity", (calibration.get("probe") or {}).get("cpu_affinity")
            )
            combined["candidates"].append(copied)
    set_digest = canonical_digest({"calibration_sha256s": combined["source_calibration_sha256s"]})
    return combined, set_digest


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise TypeError(f"{path}: root must be a JSON object")
    return value


def canonical_digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint_errors(hardware_doc: dict[str, Any], model_doc: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    hardware = hardware_doc.get("hardware")
    system = hardware_doc.get("system")
    environment = hardware_doc.get("execution_environment")
    fingerprints = hardware_doc.get("fingerprints")
    if (
        hardware_doc.get("schema") != "llm.asm.hardware-fingerprint"
        or hardware_doc.get("version") != 1
    ):
        errors.append("hardware_fingerprint_format_or_version_invalid")
    if (
        not isinstance(hardware, dict)
        or not isinstance(system, dict)
        or not isinstance(environment, dict)
        or not isinstance(fingerprints, dict)
    ):
        errors.append("hardware_fingerprint_missing_required_objects")
    else:
        if (
            not isinstance(hardware.get("cpu"), dict)
            or not isinstance(hardware.get("gpus"), list)
            or not isinstance(hardware.get("memory_bytes"), int)
        ):
            errors.append("hardware_fingerprint_inventory_incomplete")
        if not isinstance(system.get("os"), str) or not isinstance(system.get("kernel"), str):
            errors.append("hardware_fingerprint_system_software_missing")
        if not isinstance(environment.get("backends"), list):
            errors.append("hardware_fingerprint_backend_inventory_missing")
        hardware_hash = canonical_digest(hardware)
        if fingerprints.get("hardware_sha256") != hardware_hash:
            errors.append("hardware_fingerprint_digest_mismatch")
        environment_projection = {
            "hardware_sha256": hardware_hash,
            "system_software": {"os": system.get("os"), "kernel": system.get("kernel")},
            "execution_environment": environment,
        }
        if fingerprints.get("environment_sha256") != canonical_digest(environment_projection):
            errors.append("environment_fingerprint_digest_mismatch")
    model = model_doc.get("model")
    contract = model_doc.get("runtime_contract")
    model_fingerprints = model_doc.get("fingerprints")
    if (
        model_doc.get("format") != "llm-asm-model-fingerprint-v1"
        or not isinstance(model, dict)
        or not isinstance(contract, dict)
        or not isinstance(model_fingerprints, dict)
    ):
        errors.append("model_fingerprint_format_or_objects_invalid")
    else:
        model_hash = canonical_digest(model)
        if model_fingerprints.get("model_sha256") != model_hash:
            errors.append("model_fingerprint_digest_mismatch")
        contract_hash = canonical_digest({"model_sha256": model_hash, "runtime_contract": contract})
        if model_fingerprints.get("runtime_contract_sha256") != contract_hash:
            errors.append("model_runtime_contract_digest_mismatch")
    return errors


def validate_config(
    config: dict[str, Any],
    hardware_doc: dict[str, Any],
    model_doc: dict[str, Any],
    physical_gates: dict[str, bool],
    verified_model_sha256: str | None,
    visible_gpu_uuids: list[str] | None,
) -> dict[str, Any]:
    syntax_errors = validate_runtime_config(config)
    if syntax_errors:
        unsupported = [
            error.split(":", 1)[0]
            for error in syntax_errors
            if error.endswith(":unsupported_option")
        ]
        return {
            "status": "invalid",
            "schema_version": config.get("schema_version"),
            "unsupported_options": unsupported,
            "rejection_reasons": syntax_errors,
        }

    input_errors = fingerprint_errors(hardware_doc, model_doc)
    if input_errors:
        return {
            "status": "invalid",
            "schema_version": config["schema_version"],
            "unsupported_options": [],
            "rejection_reasons": input_errors,
        }
    hardware = hardware_doc.get("hardware", {})
    environment = hardware_doc.get("execution_environment", {})
    model = model_doc.get("model", {})
    expected_hash = config["model"]["sha256"]
    model_hashes = {
        item.get("sha256") for item in model.get("weights", []) if isinstance(item, dict)
    }
    errors: list[str] = []
    if verified_model_sha256 is None:
        errors.append("model_file_not_found_or_unreadable")
    elif verified_model_sha256 != expected_hash:
        errors.append("model_file_sha256_mismatch")
    if expected_hash not in model_hashes:
        errors.append("model_sha256_does_not_match_fingerprint")
    architecture = model.get("architecture") or {}
    if architecture.get("name") != "qwen3":
        errors.append("model_architecture_not_supported_by_current_runtime")
    quantizations = {
        item.get("quantization") for item in model.get("weights", []) if isinstance(item, dict)
    }
    if "Q8_0" not in quantizations:
        errors.append("model_quantization_not_supported_by_current_runtime")
    if (
        architecture.get("context_limit_tokens") is not None
        and config["runtime"]["context_tokens"] > architecture["context_limit_tokens"]
    ):
        errors.append("context_exceeds_model_limit")

    backend = config["selection"]["backend"]
    engine_backend, minimum_cc, safety_gate = BACKENDS[backend]
    backends = environment.get("backends", [])
    backend_names = {engine_backend}
    if backend == "cpu":
        backend_names.add("cpu-inkling-operator")
    backend_record = next((item for item in backends if item.get("name") in backend_names), None)
    if backend_record is None or backend_record.get("status") != "tested":
        errors.append(f"backend_not_validated:{engine_backend}")

    requirements: dict[str, Any] = {"model_architecture": "qwen3"}
    if minimum_cc is not None:
        if visible_gpu_uuids != [config["selection"]["device_uuid"]]:
            errors.append("cuda_visible_devices_must_contain_only_selected_uuid")
        requirements["min_gpu_compute_capability"] = minimum_cc
        requirements["gpu_uuid"] = config["selection"]["device_uuid"]
        requirements["physical_safety_gate"] = safety_gate
    errors.extend(
        check_candidate(
            {"requirements": requirements}, hardware, environment, model, physical_gates
        )
    )

    gpus = [
        {
            "uuid": gpu.get("uuid"),
            "name": gpu.get("name"),
            "compute_capability": gpu.get("compute_capability"),
            "vram_bytes": gpu.get("vram_bytes"),
        }
        for gpu in hardware.get("gpus", [])
    ]
    return {
        "status": "eligible" if not errors else "ineligible",
        "schema_version": config["schema_version"],
        "host": hardware_doc.get("system", {}).get("host_alias"),
        "hardware_snapshot_generated_at_utc": hardware_doc.get("generated_at_utc"),
        "hardware_sha256": hardware_doc.get("fingerprints", {}).get("hardware_sha256"),
        "model_sha256": expected_hash,
        "model_file_verified": verified_model_sha256 == expected_hash,
        "selected_backend": backend,
        "selected_device_uuid": config["selection"]["device_uuid"],
        "visible_gpu_uuids": visible_gpu_uuids,
        "selected_profile": None,
        "detected_capabilities": {
            "cpu_isa": hardware.get("cpu", {}).get("runtime_isa", []),
            "memory_bytes": hardware.get("memory_bytes"),
            "gpus": gpus,
        },
        "unsupported_options": [],
        "rejection_reasons": errors,
    }


def _metric_matches(recorded: Any, actual: float) -> bool:
    if not isinstance(recorded, (int, float)) or isinstance(recorded, bool):
        return False
    try:
        numeric = float(recorded)
    except (OverflowError, ValueError):
        return False
    return math.isfinite(numeric) and math.isclose(numeric, actual, rel_tol=1e-9, abs_tol=1e-6)


def _candidate_measurement_errors(candidate: dict[str, Any]) -> list[str]:
    runs = candidate.get("runs")
    if not isinstance(runs, list) or not runs:
        return ["measurement_runs_missing"]
    sequences: set[tuple[int, ...]] = set()
    prefill: list[float] = []
    decode: list[float] = []
    for run in runs:
        if not isinstance(run, dict):
            return ["measurement_run_invalid"]
        tokens = run.get("generated_token_ids")
        if (
            not isinstance(tokens, list)
            or not tokens
            or any(
                not isinstance(token, int) or isinstance(token, bool) or token < 0
                for token in tokens
            )
        ):
            return ["measurement_tokens_invalid"]
        sequences.add(tuple(tokens))
        for key, values in (
            ("prefill_tokens_per_second", prefill),
            ("decode_tokens_per_second", decode),
        ):
            metric = run.get(key)
            if not isinstance(metric, (int, float)) or isinstance(metric, bool):
                return ["measurement_throughput_invalid"]
            try:
                numeric = float(metric)
            except (OverflowError, ValueError):
                return ["measurement_throughput_invalid"]
            if not math.isfinite(numeric) or numeric <= 0:
                return ["measurement_throughput_invalid"]
            values.append(numeric)
    if len(sequences) != 1 or candidate.get("token_sequences_consistent") is not True:
        return ["measurement_output_inconsistent"]
    if list(next(iter(sequences))) != candidate.get("generated_token_ids"):
        return ["measurement_output_inconsistent"]

    median_prefill = float(statistics.median(prefill))
    median_decode = float(statistics.median(decode))
    score = math.sqrt(median_prefill * median_decode)
    for key, expected in (
        ("prefill_tokens_per_second", median_prefill),
        ("decode_tokens_per_second", median_decode),
    ):
        summary = candidate.get(key)
        if not isinstance(summary, dict) or not _metric_matches(summary.get("median"), expected):
            return ["measurement_summary_mismatch"]
    if not _metric_matches(candidate.get("balanced_score"), score):
        return ["measurement_score_mismatch"]
    return []


def recommend_profile(
    *,
    config: dict[str, Any],
    calibration: dict[str, Any],
    hardware_doc: dict[str, Any],
    model_doc: dict[str, Any],
    physical_gates: dict[str, bool],
    verified_model_sha256: str | None,
    cpu_binary_sha256: str | None,
    gpu_binary_sha256: str | None,
    visible_gpu_uuids: list[str] | None,
    calibration_sha256: str | None = None,
    include_candidate_details: bool = False,
) -> dict[str, Any]:
    """Replay a saved fixed-probe calibration and recommend one eligible profile.

    This function does not probe hardware or apply the returned configuration.
    """
    config_errors = validate_runtime_config(config)
    if config_errors:
        raise RecommendationError("config_invalid:" + ";".join(config_errors))
    if config["sampling"]["temperature"] != 0 or config["sampling"]["think"]:
        raise RecommendationError("automatic_recommendation_requires_greedy_non_think_workload")
    probe = calibration.get("probe")
    if not isinstance(probe, dict):
        raise RecommendationError("calibration_probe_invalid")
    prompt_ids = probe.get("prompt_token_ids")
    if (
        not isinstance(prompt_ids, list)
        or not prompt_ids
        or any(
            not isinstance(token, int) or isinstance(token, bool) or token < 0
            for token in prompt_ids
        )
    ):
        raise RecommendationError("calibration_probe_invalid")
    if config["runtime"]["context_tokens"] != probe.get("context_tokens") or config["runtime"][
        "max_new_tokens"
    ] != probe.get("max_new_tokens"):
        raise RecommendationError("config_workload_does_not_match_calibration_probe")
    if (
        calibration.get("schema") != "llm.asm.first-run-calibration-v1"
        or calibration.get("status") != "complete"
    ):
        raise RecommendationError("calibration_format_or_status_invalid")
    if any(not isinstance(value, bool) for value in physical_gates.values()):
        raise RecommendationError("physical_gate_values_must_be_boolean")
    if visible_gpu_uuids is not None and (
        any(not isinstance(uuid, str) or not uuid.startswith("GPU-") for uuid in visible_gpu_uuids)
        or len(set(visible_gpu_uuids)) != len(visible_gpu_uuids)
    ):
        raise RecommendationError("visible_gpu_uuids_invalid")

    hardware_errors = fingerprint_errors(hardware_doc, model_doc)
    if hardware_errors:
        raise RecommendationError("fingerprint_invalid:" + ";".join(hardware_errors))
    hardware_sha = hardware_doc["fingerprints"]["hardware_sha256"]
    model_sha = model_doc["fingerprints"]["model_sha256"]
    if verified_model_sha256 is None:
        raise RecommendationError("model_file_not_found_or_unreadable")
    expected_model_sha = config["model"]["sha256"]
    if verified_model_sha256 != expected_model_sha:
        raise RecommendationError("model_file_sha256_mismatch")
    if calibration.get("hardware_sha256") != hardware_sha:
        global_identity_error = "calibration_hardware_fingerprint_mismatch"
    elif (
        calibration.get("model_fingerprint_sha256") != model_sha
        or calibration.get("model_file_sha256") != expected_model_sha
    ):
        global_identity_error = "calibration_model_identity_mismatch"
    else:
        global_identity_error = None

    candidates = calibration.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise RecommendationError("calibration_candidates_missing")
    baseline_sequences = {
        tuple(candidate.get("generated_token_ids", []))
        for candidate in candidates
        if isinstance(candidate, dict)
        and candidate.get("backend") == "cpu"
        and not _candidate_measurement_errors(candidate)
    }
    rejected: list[dict[str, Any]] = []
    eligible: list[tuple[int, dict[str, Any], dict[str, Any], float]] = []
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, dict):
            rejected.append({"candidate_index": index, "rejection_reasons": ["candidate_invalid"]})
            continue
        backend = candidate.get("backend")
        device_uuid = candidate.get("device_uuid")
        threads = candidate.get("threads")
        reasons: list[str] = []
        if global_identity_error:
            reasons.append(global_identity_error)
        if not isinstance(backend, str) or backend not in {"cpu", "cuda-volta", "cuda-sm80"}:
            reasons.append("candidate_backend_unsupported")
        if not isinstance(threads, int) or isinstance(threads, bool) or not 1 <= threads <= 256:
            reasons.append("candidate_threads_invalid")
        if backend == "cpu":
            if device_uuid is not None:
                reasons.append("cpu_candidate_has_device_uuid")
            if candidate.get("_source_cpu_affinity", (probe or {}).get("cpu_affinity")) is not None:
                reasons.append("cpu_affinity_not_representable_in_runtime_config")
            if (
                candidate.get("_source_cpu_binary_sha256", calibration.get("cpu_binary_sha256"))
                != cpu_binary_sha256
                or cpu_binary_sha256 is None
            ):
                reasons.append("cpu_binary_sha256_mismatch")
        else:
            if not isinstance(device_uuid, str):
                reasons.append("gpu_candidate_device_uuid_invalid")
            if (
                candidate.get("_source_gpu_binary_sha256", calibration.get("gpu_binary_sha256"))
                != gpu_binary_sha256
                or gpu_binary_sha256 is None
            ):
                reasons.append("gpu_binary_sha256_mismatch")
            if (
                candidate.get(
                    "_source_cross_backend_token_parity",
                    calibration.get("cross_backend_token_parity"),
                )
                is not True
            ):
                reasons.append("cross_backend_token_parity_missing")
        reasons.extend(_candidate_measurement_errors(candidate))
        token_ids = candidate.get("generated_token_ids")
        if backend == "cpu" and len(baseline_sequences) != 1:
            reasons.append("cpu_reference_not_unique")
        if backend != "cpu" and (
            len(baseline_sequences) != 1 or tuple(token_ids or []) not in baseline_sequences
        ):
            reasons.append("generated_token_mismatch")

        preflight = candidate.get("preflight")
        if not isinstance(preflight, dict):
            reasons.append("candidate_preflight_missing")
        else:
            if preflight.get("status") != "eligible":
                recorded_reasons = preflight.get("rejection_reasons")
                if (
                    isinstance(recorded_reasons, list)
                    and all(isinstance(reason, str) for reason in recorded_reasons)
                    and recorded_reasons
                ):
                    reasons.extend(recorded_reasons)
                else:
                    reasons.append("recorded_preflight_not_eligible")
            if preflight.get("hardware_sha256") != hardware_sha:
                reasons.append("recorded_preflight_hardware_mismatch")
            if preflight.get("model_sha256") != expected_model_sha:
                reasons.append("recorded_preflight_model_mismatch")
            if (
                preflight.get("selected_backend") != backend
                or preflight.get("selected_device_uuid") != device_uuid
            ):
                reasons.append("recorded_preflight_candidate_mismatch")

        measured = _candidate_measurement_errors(candidate)
        if (
            not measured
            and isinstance(threads, int)
            and not isinstance(threads, bool)
            and backend in BACKENDS
        ):
            candidate_config = copy.deepcopy(config)
            candidate_config["selection"] = {"backend": backend, "device_uuid": device_uuid}
            candidate_config["runtime"]["threads"] = threads
            live_check = validate_config(
                candidate_config,
                hardware_doc,
                model_doc,
                physical_gates,
                verified_model_sha256,
                visible_gpu_uuids,
            )
            reasons.extend(live_check["rejection_reasons"])

        reasons = list(dict.fromkeys(reasons))
        score = candidate.get("balanced_score")
        score_value = (
            float(score) if isinstance(score, (int, float)) and not isinstance(score, bool) else 0.0
        )
        candidate_result = {
            "candidate_index": index,
            "backend": backend if isinstance(backend, str) else None,
            "device_uuid": device_uuid if isinstance(device_uuid, str) else None,
            "threads": threads
            if isinstance(threads, int) and not isinstance(threads, bool)
            else None,
            "rejection_reasons": reasons,
        }
        source_sha = candidate.get("_source_calibration_sha256")
        source_index = candidate.get("_source_candidate_index")
        if isinstance(source_sha, str):
            candidate_result["source_calibration_sha256"] = source_sha
        if isinstance(source_index, int):
            candidate_result["source_candidate_index"] = source_index
        if reasons:
            rejected.append(candidate_result)
        else:
            eligible.append((index, candidate, candidate_result, score_value))

    if not eligible:
        return {
            "schema": "llm.asm.automatic-recommendation-v1",
            "status": "no_eligible_candidates",
            "mode": "automatic",
            "hardware_sha256": hardware_sha,
            "model_sha256": expected_model_sha,
            "calibration_sha256": calibration_sha256 or canonical_digest(calibration),
            "visible_gpu_uuids": visible_gpu_uuids or [],
            "selected_profile": None,
            "suggested_config": None,
            "decision_reasons": [
                "No measured candidate passed identity, determinism, parity, capability and safety checks."
            ],
            "rejected_candidates": rejected,
            "application": "not_applied",
            "limitations": [
                "This is an offline recommendation from a fixed calibration probe; it does not detect current live hardware state.",
                "Declared visible GPU UUIDs and physical gates are caller-supplied inputs.",
                "The suggested configuration is not loaded or applied to an inference runtime.",
            ],
        }

    index, selected, _, score = min(
        eligible,
        key=lambda item: (
            -item[3],
            item[1]["backend"] != "cpu",
            item[1]["backend"],
            item[1].get("device_uuid") or "",
            item[1]["threads"],
            item[0],
        ),
    )
    calibration_id = calibration_sha256 or canonical_digest(calibration)
    profile_material = {
        "calibration_sha256": calibration_id,
        "source_calibration_sha256": selected.get("_source_calibration_sha256", calibration_id),
        "candidate_index": selected.get("_source_candidate_index", index),
        "hardware_sha256": hardware_sha,
        "model_sha256": expected_model_sha,
        "backend": selected["backend"],
        "device_uuid": selected.get("device_uuid"),
        "threads": selected["threads"],
    }
    profile_id = canonical_digest(profile_material)
    candidate_config = copy.deepcopy(config)
    candidate_config["selection"] = {
        "backend": selected["backend"],
        "device_uuid": selected.get("device_uuid"),
    }
    candidate_config["runtime"]["threads"] = selected["threads"]
    measured_profile = {
        "profile_id": profile_id,
        "calibration_sha256": calibration_id,
        "candidate_index": index,
        "source_calibration_sha256": selected.get("_source_calibration_sha256", calibration_id),
        "source_candidate_index": selected.get("_source_candidate_index", index),
        "backend": selected["backend"],
        "device_uuid": selected.get("device_uuid"),
        "threads": selected["threads"],
        "cpu_affinity": (
            selected.get("_source_cpu_affinity", (probe or {}).get("cpu_affinity"))
            if selected["backend"] == "cpu"
            else None
        ),
        "context_tokens": config["runtime"]["context_tokens"],
        "max_new_tokens": config["runtime"]["max_new_tokens"],
        "prefill_tokens_per_second": selected["prefill_tokens_per_second"],
        "decode_tokens_per_second": selected["decode_tokens_per_second"],
        "balanced_score": score,
        "token_parity_verified": selected["backend"] == "cpu"
        or selected.get(
            "_source_cross_backend_token_parity", calibration.get("cross_backend_token_parity")
        )
        is True,
    }
    result = {
        "schema": "llm.asm.automatic-recommendation-v1",
        "status": "selected",
        "mode": "automatic",
        "hardware_sha256": hardware_sha,
        "model_sha256": expected_model_sha,
        "calibration_sha256": calibration_id,
        "visible_gpu_uuids": visible_gpu_uuids or [],
        "selected_profile": measured_profile,
        "suggested_config": candidate_config,
        "decision_reasons": [
            "Calibration model, hardware and runtime binary identities match the supplied files and fingerprints.",
            "The candidate's repeated measurements and generated-token IDs passed stability checks.",
            "The selected candidate passed current offline capability and physical-gate validation.",
            "The candidate has the highest geometric mean of median prefill and decode throughput among eligible candidates; ties prefer CPU.",
        ],
        "rejected_candidates": rejected,
        "application": "not_applied",
        "limitations": [
            "This is an offline recommendation from a fixed calibration probe; it does not detect current live hardware state.",
            "Declared visible GPU UUIDs and physical gates are caller-supplied inputs.",
            "The suggested configuration is not loaded or applied to an inference runtime.",
        ],
    }
    if include_candidate_details:
        result["eligible_candidates"] = [
            {
                "candidate_index": candidate_index,
                "source_calibration_sha256": candidate.get(
                    "_source_calibration_sha256", calibration_id
                ),
                "source_candidate_index": candidate.get("_source_candidate_index", candidate_index),
                "backend": candidate["backend"],
                "device_uuid": candidate.get("device_uuid"),
                "threads": candidate["threads"],
                "prefill_median": candidate["prefill_tokens_per_second"]["median"],
                "decode_median": candidate["decode_tokens_per_second"]["median"],
                "balanced_score": candidate["balanced_score"],
                "token_parity_verified": candidate["backend"] == "cpu"
                or candidate.get(
                    "_source_cross_backend_token_parity",
                    calibration.get("cross_backend_token_parity"),
                )
                is True,
            }
            for candidate_index, candidate, _, _ in eligible
        ]
    return result


def optimal_profile(
    *, max_threads: int | None = None, allowed_backends: list[str] | None = None, **inputs: Any
) -> dict[str, Any]:
    """Select the balanced geometric-mean winner from the eligible Pareto frontier."""
    if max_threads is not None and (
        isinstance(max_threads, bool)
        or not isinstance(max_threads, int)
        or not 1 <= max_threads <= 256
    ):
        raise RecommendationError("max_threads_must_be_in_range_1_256")
    supported_backends = {"cpu", "cuda-volta", "cuda-sm80"}
    if allowed_backends is not None and (
        not allowed_backends
        or any(item not in supported_backends for item in allowed_backends)
        or len(set(allowed_backends)) != len(allowed_backends)
    ):
        raise RecommendationError("allowed_backends_invalid")
    replay = recommend_profile(**inputs, include_candidate_details=True)
    eligible = replay.get("eligible_candidates", [])
    constrained = []
    constraint_rejections = []
    for candidate in eligible:
        reasons = []
        if max_threads is not None and candidate["threads"] > max_threads:
            reasons.append("max_threads_exceeded")
        if allowed_backends is not None and candidate["backend"] not in allowed_backends:
            reasons.append("backend_not_allowed")
        if reasons:
            constraint_rejections.append({**candidate, "rejection_reasons": reasons})
        else:
            constrained.append(candidate)

    def stable_order(item):
        return (
            item["backend"] != "cpu",
            item["backend"],
            item["device_uuid"] or "",
            item["threads"],
            item["candidate_index"],
        )

    distinct_measurements = []
    seen_measurements = set()
    for candidate in sorted(constrained, key=stable_order):
        metrics = (candidate["prefill_median"], candidate["decode_median"])
        if metrics not in seen_measurements:
            distinct_measurements.append(candidate)
            seen_measurements.add(metrics)
    frontier = [
        candidate
        for candidate in distinct_measurements
        if not any(
            other is not candidate
            and other["prefill_median"] >= candidate["prefill_median"]
            and other["decode_median"] >= candidate["decode_median"]
            and (
                other["prefill_median"] > candidate["prefill_median"]
                or other["decode_median"] > candidate["decode_median"]
            )
            for other in distinct_measurements
        )
    ]
    frontier.sort(key=lambda item: (-item["balanced_score"], *stable_order(item)))
    selected = frontier[0] if frontier else None
    result = {
        "schema": "llm.asm.optimal-recommendation-v1",
        "status": "selected" if selected else "no_eligible_candidates",
        "mode": "optimal",
        "hardware_sha256": replay["hardware_sha256"],
        "model_sha256": replay["model_sha256"],
        "calibration_sha256": replay["calibration_sha256"],
        "workload": {
            "context_tokens": inputs["config"]["runtime"]["context_tokens"],
            "max_new_tokens": inputs["config"]["runtime"]["max_new_tokens"],
        },
        "constraints": {"max_threads": max_threads, "allowed_backends": allowed_backends},
        "pareto_frontier": frontier,
        "selected_profile": selected,
        "suggested_config": None,
        "decision_reasons": [
            "Only candidates that passed identity, deterministic-output, parity, capability and safety checks were considered.",
            "Dominated candidates were removed using median prefill and decode throughput.",
            (
                "The selected Pareto candidate maximizes the geometric mean of median prefill and decode throughput; ties prefer CPU and then stable profile order."
                if selected
                else "No candidate remains after eligibility checks and the supplied constraints."
            ),
        ],
        "rejected_candidates": replay.get("rejected_candidates", []) + constraint_rejections,
        "application": "not_applied",
        "limitations": replay.get("limitations", []),
    }
    if selected:
        suggested = copy.deepcopy(inputs["config"])
        suggested["selection"] = {
            "backend": selected["backend"],
            "device_uuid": selected["device_uuid"],
        }
        suggested["runtime"]["threads"] = selected["threads"]
        result["suggested_config"] = suggested
    return result


EXPERT_SUPPORTED_PATHS = frozenset(
    {
        "selection.backend",
        "selection.device_uuid",
        "runtime.threads",
        "runtime.context_tokens",
        "runtime.max_new_tokens",
        "sampling.temperature",
        "sampling.top_p",
        "sampling.seed",
        "sampling.think",
    }
)
EXPERT_UNSUPPORTED_CONTROLS = (
    "cpu_isa",
    "cpu_affinity",
    "gpu_batch",
    "quantization",
    "kv_cache",
    "dflash2",
    "table_cache",
    "expert_placement",
)


def apply_expert_overrides(
    config: dict[str, Any],
    defaults: dict[str, Any],
    override_specs: list[str],
    reset_paths: list[str],
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """Apply allowlisted v1 CLI controls and reset paths to their supplied defaults."""
    for label, candidate in (("config", config), ("defaults", defaults)):
        errors = validate_runtime_config(candidate)
        if errors:
            raise RecommendationError(f"{label}_invalid:" + ";".join(errors))
    if config["model"] != defaults["model"]:
        raise RecommendationError("defaults_model_identity_mismatch")

    overrides: dict[str, Any] = {}
    for spec in override_specs:
        path, separator, raw_value = spec.partition("=")
        if not separator or not raw_value:
            raise RecommendationError("override_must_be_path_equals_json_value")
        if path not in EXPERT_SUPPORTED_PATHS:
            raise RecommendationError(f"unsupported_expert_option:{path}")
        if path in overrides:
            raise RecommendationError(f"duplicate_expert_override:{path}")
        try:
            overrides[path] = json.loads(raw_value)
        except json.JSONDecodeError as exc:
            raise RecommendationError(f"override_value_must_be_json:{path}") from exc

    if len(set(reset_paths)) != len(reset_paths):
        raise RecommendationError("duplicate_expert_reset")
    for path in reset_paths:
        if path not in EXPERT_SUPPORTED_PATHS:
            raise RecommendationError(f"unsupported_expert_option:{path}")
        if path in overrides:
            raise RecommendationError(f"expert_override_reset_conflict:{path}")

    result = copy.deepcopy(config)
    for path, value in overrides.items():
        section, key = path.split(".", maxsplit=1)
        result[section][key] = value
    for path in reset_paths:
        section, key = path.split(".", maxsplit=1)
        result[section][key] = copy.deepcopy(defaults[section][key])

    errors = validate_runtime_config(result)
    if errors:
        raise RecommendationError("expert_config_invalid:" + ";".join(errors))
    active_overrides = {}
    for path in sorted(EXPERT_SUPPORTED_PATHS):
        section, key = path.split(".", maxsplit=1)
        if result[section][key] != defaults[section][key]:
            active_overrides[path] = result[section][key]
    return result, active_overrides, list(reset_paths)


CUSTOM_OBJECTIVES = ("speed", "intelligence_quality", "concurrency", "latency")


def custom_profile(
    *,
    weights: dict[str, float],
    max_threads: int | None = None,
    allowed_backends: list[str] | None = None,
    **inputs: Any,
) -> dict[str, Any]:
    """Apply user preference weights only where measured objective data exists."""
    if (
        set(weights) != set(CUSTOM_OBJECTIVES)
        or any(
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not math.isfinite(weight)
            or weight < 0
            or weight > 1
            for weight in weights.values()
        )
        or not math.isclose(sum(weights.values()), 1.0, rel_tol=0.0, abs_tol=1e-9)
    ):
        raise RecommendationError("custom_weights_invalid")

    total_weight = sum(weights.values())
    normalized_weights = {
        objective: weights[objective] / total_weight for objective in CUSTOM_OBJECTIVES
    }
    measured = optimal_profile(max_threads=max_threads, allowed_backends=allowed_backends, **inputs)
    weighted = [objective for objective in CUSTOM_OBJECTIVES if normalized_weights[objective] > 0]
    unmeasured = [objective for objective in weighted if objective != "speed"]
    status = "needs_measurements" if unmeasured else measured["status"]
    available_profile = measured.get("selected_profile") if status == "selected" else None
    metric_availability = {
        "speed": "measured prefill and decode token rates; selected with their geometric mean",
        "intelligence_quality": "token identity is only a pass/fail parity gate; no intelligence or quality score is measured",
        "concurrency": "not measured by the fixed-probe calibration",
        "latency": "not measured as request or time-to-first-token latency; decode throughput is not substituted",
    }
    return {
        "schema": "llm.asm.custom-recommendation-v1",
        "status": status,
        "mode": "custom",
        "hardware_sha256": measured["hardware_sha256"],
        "model_sha256": measured["model_sha256"],
        "calibration_sha256": measured["calibration_sha256"],
        "workload": measured["workload"],
        "constraints": measured["constraints"],
        "preference_weights": normalized_weights,
        "weighted_objectives": weighted,
        "unmeasured_weighted_objectives": unmeasured,
        "metric_availability": metric_availability,
        "score_definition": "geometric mean of median prefill and decode token rates"
        if weighted == ["speed"]
        else None,
        "selected_profile": available_profile,
        "suggested_config": measured.get("suggested_config") if status == "selected" else None,
        "decision_reasons": (
            [
                "Only speed has a compatible measured objective score; user weights were applied without mapping preferences to a quantization level."
            ]
            if status == "selected"
            else [
                "At least one weighted objective has no compatible measurement, so no profile was selected."
            ]
            if status == "needs_measurements"
            else [
                "No measured profile passed the workload, identity, capability and safety constraints."
            ]
        ),
        "rejected_candidates": measured.get("rejected_candidates", []),
        "application": "not_applied",
        "limitations": [
            "This offline result uses only the fixed calibration workload and caller-supplied hardware, visibility and physical-gate evidence.",
            "Intelligence/quality, concurrency and request latency require separately validated measurement protocols before they can affect selection.",
            "Custom weights express preference and never select or imply a quantization level by themselves.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    dump = commands.add_parser("dump", help="read and print a v1 config as normalized JSON")
    dump.add_argument("--config", required=True, type=Path)
    validate = commands.add_parser("validate", help="check schema shape and capability eligibility")
    validate.add_argument("--config", required=True, type=Path)
    validate.add_argument("--hardware", required=True, type=Path)
    validate.add_argument("--model-fingerprint", required=True, type=Path)
    validate.add_argument(
        "--physical-gates", type=Path, help="JSON object mapping named safety gates to booleans"
    )
    recommend = commands.add_parser(
        "recommend", help="replay saved measurements and recommend an eligible profile"
    )
    recommend.add_argument(
        "--config",
        required=True,
        type=Path,
        help="manual config template defining the measured workload",
    )
    recommend.add_argument("--hardware", required=True, type=Path)
    recommend.add_argument("--model-fingerprint", required=True, type=Path)
    recommend.add_argument(
        "--calibration",
        required=True,
        action="append",
        type=Path,
        help="complete calibration result; repeat to compare compatible captures",
    )
    recommend.add_argument("--cpu-binary", required=True, type=Path)
    recommend.add_argument("--gpu-binary", type=Path)
    recommend.add_argument(
        "--physical-gates", type=Path, help="JSON object mapping named safety gates to booleans"
    )
    recommend.add_argument(
        "--visible-gpu-uuid",
        action="append",
        default=[],
        help="UUID declared visible to the eventual runtime; repeat to declare multiple devices",
    )
    optimal = commands.add_parser(
        "optimal", help="select a balanced Pareto profile under explicit constraints"
    )
    optimal.add_argument(
        "--config",
        required=True,
        type=Path,
        help="manual config template defining the measured workload",
    )
    optimal.add_argument("--hardware", required=True, type=Path)
    optimal.add_argument("--model-fingerprint", required=True, type=Path)
    optimal.add_argument(
        "--calibration",
        required=True,
        action="append",
        type=Path,
        help="complete calibration result; repeat to compare compatible captures",
    )
    optimal.add_argument("--cpu-binary", required=True, type=Path)
    optimal.add_argument("--gpu-binary", type=Path)
    optimal.add_argument(
        "--physical-gates", type=Path, help="JSON object mapping named safety gates to booleans"
    )
    optimal.add_argument(
        "--visible-gpu-uuid",
        action="append",
        default=[],
        help="UUID declared visible to the eventual runtime; repeat to declare multiple devices",
    )
    optimal.add_argument(
        "--max-threads", type=int, help="exclude candidates above this worker-thread count"
    )
    optimal.add_argument(
        "--allowed-backend",
        action="append",
        choices=sorted(BACKENDS),
        help="restrict the candidate set; repeat to allow multiple backends",
    )
    expert = commands.add_parser("expert", help="edit allowlisted supported manual controls")
    expert.add_argument("--config", required=True, type=Path, help="current runtime config")
    expert.add_argument(
        "--defaults", required=True, type=Path, help="validated base config used by --reset"
    )
    expert.add_argument("--hardware", required=True, type=Path)
    expert.add_argument("--model-fingerprint", required=True, type=Path)
    expert.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="PATH=JSON",
        help="set one supported dotted config path; repeatable",
    )
    expert.add_argument(
        "--reset",
        action="append",
        default=[],
        metavar="PATH",
        help="restore a supported path from --defaults; repeatable",
    )
    expert.add_argument(
        "--physical-gates", type=Path, help="JSON object mapping named safety gates to booleans"
    )
    expert.add_argument(
        "--visible-gpu-uuid",
        action="append",
        default=[],
        help="UUID declared visible to the eventual runtime; repeat to declare multiple devices",
    )
    custom = commands.add_parser(
        "custom", help="apply explicit objective weights only to measured dimensions"
    )
    custom.add_argument(
        "--config",
        required=True,
        type=Path,
        help="manual config template defining the measured workload",
    )
    custom.add_argument("--hardware", required=True, type=Path)
    custom.add_argument("--model-fingerprint", required=True, type=Path)
    custom.add_argument(
        "--calibration",
        required=True,
        action="append",
        type=Path,
        help="complete calibration result; repeat to compare compatible captures",
    )
    custom.add_argument("--cpu-binary", required=True, type=Path)
    custom.add_argument("--gpu-binary", type=Path)
    custom.add_argument(
        "--physical-gates", type=Path, help="JSON object mapping named safety gates to booleans"
    )
    custom.add_argument(
        "--visible-gpu-uuid",
        action="append",
        default=[],
        help="UUID declared visible to the eventual runtime; repeat to declare multiple devices",
    )
    custom.add_argument(
        "--max-threads", type=int, help="exclude candidates above this worker-thread count"
    )
    custom.add_argument(
        "--allowed-backend",
        action="append",
        choices=sorted(BACKENDS),
        help="restrict the candidate set; repeat to allow multiple backends",
    )
    for name in CUSTOM_OBJECTIVES:
        custom.add_argument(
            f"--weight-{name.replace('_', '-')}",
            required=True,
            type=float,
            help=f"preference weight for {name.replace('_', ' ')} (all weights must sum to 1)",
        )
    args = parser.parse_args(argv)
    try:
        config = read_json(args.config)
        syntax_errors = validate_runtime_config(config)
        if args.command == "dump":
            unsupported = [
                error.split(":", 1)[0]
                for error in syntax_errors
                if error.endswith(":unsupported_option")
            ]
            result = {
                "schema_version": config.get("schema_version"),
                "valid": not syntax_errors,
                "unsupported_options": unsupported,
                "errors": syntax_errors,
                "config": config,
            }
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0 if not syntax_errors else 2
        if args.command == "expert":
            defaults = read_json(args.defaults)
            edited_config, active_overrides, reset = apply_expert_overrides(
                config, defaults, args.override, args.reset
            )
            hardware = read_json(args.hardware)
            model = read_json(args.model_fingerprint)
            gates = read_json(args.physical_gates) if args.physical_gates else {}
            if any(not isinstance(value, bool) for value in gates.values()):
                raise ValueError("physical gate values must be booleans")
            model_path = Path(edited_config["model"]["path"])
            if not model_path.is_absolute():
                model_path = Path.cwd() / model_path
            visible = args.visible_gpu_uuid or None
            if visible is None and "CUDA_VISIBLE_DEVICES" in os.environ:
                visible = [item for item in os.environ["CUDA_VISIBLE_DEVICES"].split(",") if item]
            validation = validate_config(
                edited_config,
                hardware,
                model,
                gates,
                file_sha256(model_path) if model_path.is_file() else None,
                visible,
            )
            result = {
                "schema": "llm.asm.expert-config-result-v1",
                "mode": "expert",
                "status": validation["status"],
                "config": edited_config,
                "active_overrides": active_overrides,
                "reset_paths": reset,
                "supported_override_paths": sorted(EXPERT_SUPPORTED_PATHS),
                "unsupported_controls": list(EXPERT_UNSUPPORTED_CONTROLS),
                "validation": validation,
                "application": "not_applied",
            }
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0 if validation["status"] == "eligible" else 2
        if args.command in {"recommend", "optimal", "custom"}:
            hardware = read_json(args.hardware)
            model = read_json(args.model_fingerprint)
            calibration_docs = [read_json(path) for path in args.calibration]
            calibration, calibration_sha = combine_calibrations(
                calibration_docs,
                [file_sha256(path) for path in args.calibration],
            )
            gates = read_json(args.physical_gates) if args.physical_gates else {}
            if any(not isinstance(value, bool) for value in gates.values()):
                raise ValueError("physical gate values must be booleans")
            model_path = Path(config["model"]["path"])
            if not model_path.is_absolute():
                model_path = Path.cwd() / model_path
            recommend_inputs: dict[str, Any] = {
                "config": config,
                "calibration": calibration,
                "hardware_doc": hardware,
                "model_doc": model,
                "physical_gates": gates,
                "verified_model_sha256": file_sha256(model_path) if model_path.is_file() else None,
                "cpu_binary_sha256": file_sha256(args.cpu_binary)
                if args.cpu_binary.is_file()
                else None,
                "gpu_binary_sha256": file_sha256(args.gpu_binary)
                if args.gpu_binary and args.gpu_binary.is_file()
                else None,
                "visible_gpu_uuids": args.visible_gpu_uuid or None,
                "calibration_sha256": calibration_sha,
            }
            if args.command == "optimal":
                result = optimal_profile(
                    **recommend_inputs,
                    max_threads=args.max_threads,
                    allowed_backends=args.allowed_backend,
                )
            elif args.command == "custom":
                result = custom_profile(
                    **recommend_inputs,
                    max_threads=args.max_threads,
                    allowed_backends=args.allowed_backend,
                    weights={
                        objective: getattr(args, f"weight_{objective}")
                        for objective in CUSTOM_OBJECTIVES
                    },
                )
            else:
                result = recommend_profile(**recommend_inputs)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0 if result["status"] == "selected" else 2
        hardware = read_json(args.hardware)
        model = read_json(args.model_fingerprint)
        gates = read_json(args.physical_gates) if args.physical_gates else {}
        if any(not isinstance(value, bool) for value in gates.values()):
            raise ValueError("physical gate values must be booleans")
        model_path = Path(config.get("model", {}).get("path", ""))
        if not model_path.is_absolute():
            model_path = Path.cwd() / model_path
        verified_hash = file_sha256(model_path) if model_path.is_file() else None
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        visible_uuids = None if visible is None else [item for item in visible.split(",") if item]
        result = validate_config(config, hardware, model, gates, verified_hash, visible_uuids)
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        print(json.dumps({"status": "invalid", "errors": [str(exc)]}, indent=2), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "eligible" else 2


if __name__ == "__main__":
    raise SystemExit(main())
