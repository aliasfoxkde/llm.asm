#!/usr/bin/env python3
"""Persist and reuse provenance-bound bounded-search results and raw logs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ARTIFACT_SCHEMA = "llm.asm.bounded-search-artifact-v1"
SUPPORTED_SEARCH_SCHEMAS = {
    "llm.asm.bounded-cpu-search-v1",
    "llm.asm.bounded-gpu-search-v1",
}
SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
COMMIT_RE = re.compile(r"[0-9a-f]{7,40}\Z")
ARTIFACT_FILES = ("manifest.json", "result.json")


class SearchArtifactError(ValueError):
    """Raised when a search artifact is incomplete, stale, or corrupt."""


def _canonical_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise SearchArtifactError("artifact_json_not_canonicalizable") from exc


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SearchArtifactError(f"invalid_json:{path.name}") from exc
    if not isinstance(value, dict):
        raise SearchArtifactError(f"json_object_required:{path.name}")
    return value


def _candidate_identity(result: dict[str, Any]) -> list[dict[str, Any]]:
    candidates = result.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise SearchArtifactError("search_candidates_required")
    identity: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in candidates:
        if not isinstance(row, dict):
            raise SearchArtifactError("candidate_record_must_be_object")
        candidate_id = row.get("candidate_id")
        if (
            not isinstance(candidate_id, str)
            or not candidate_id
            or candidate_id in seen
        ):
            raise SearchArtifactError("candidate_id_invalid_or_duplicate")
        seen.add(candidate_id)
        config = {
            key: value
            for key, value in row.items()
            if key not in {"measurements", "failures", "preflight"}
        }
        preflight = row.get("preflight")
        if isinstance(preflight, dict):
            config["eligibility"] = {
                key: preflight.get(key)
                for key in ("status", "rejection_reasons")
                if key in preflight
            }
        identity.append(config)
    return identity


def search_identity(result: dict[str, Any]) -> dict[str, Any]:
    """Return stable inputs that make a prior search safe to identify/reuse."""
    schema = result.get("schema")
    if schema not in SUPPORTED_SEARCH_SCHEMAS:
        raise SearchArtifactError("unsupported_bounded_search_schema")
    runtime_hash = result.get("cpu_binary_sha256", result.get("binary_sha256"))
    required = {
        "source_commit": result.get("source_commit"),
        "search_tool_sha256": result.get("search_tool_sha256"),
        "runtime_binary_sha256": runtime_hash,
        "model_sha256": result.get("model_sha256"),
        "hardware_sha256": result.get("hardware_sha256"),
    }
    if any(not isinstance(value, str) or not value for value in required.values()):
        raise SearchArtifactError("search_provenance_fields_required")
    for key in (
        "search_tool_sha256",
        "runtime_binary_sha256",
        "model_sha256",
        "hardware_sha256",
    ):
        value = required[key]
        if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
            raise SearchArtifactError("search_provenance_hash_invalid")
    source_commit = required["source_commit"]
    if not isinstance(source_commit, str) or not COMMIT_RE.fullmatch(source_commit):
        raise SearchArtifactError("search_source_commit_invalid")
    identity: dict[str, Any] = {
        "search_schema": schema,
        **required,
        "model_fingerprint_sha256": result.get("model_fingerprint_sha256"),
        "gpu_uuid": result.get("gpu_uuid"),
        "configured_power_limit_watts": result.get("configured_power_limit_watts"),
        "policy": result.get("policy"),
        "probe": result.get("probe", result.get("model_context")),
        "limits": result.get("limits"),
        "candidates": _candidate_identity(result),
    }
    if not isinstance(identity["policy"], dict) or not isinstance(
        identity["probe"], dict
    ):
        raise SearchArtifactError("search_policy_and_probe_identity_required")
    _canonical_bytes(identity)
    return identity


def _selected_ids(result: dict[str, Any]) -> tuple[str, list[str]]:
    search = result.get("search")
    if not isinstance(search, dict):
        search = {}
    best = result.get("best_candidate_id", search.get("best_candidate_id"))
    near = result.get("near_best_candidate_ids", search.get("near_best_candidate_ids"))
    candidates = result.get("candidates")
    if (
        not isinstance(best, str)
        or not isinstance(near, list)
        or not isinstance(candidates, list)
    ):
        raise SearchArtifactError("best_and_near_best_candidates_required")
    candidate_ids = {
        row.get("candidate_id") for row in candidates if isinstance(row, dict)
    }
    if best not in candidate_ids or best not in near:
        raise SearchArtifactError("selected_candidate_ids_not_in_search")
    if any(not isinstance(item, str) or item not in candidate_ids for item in near):
        raise SearchArtifactError("near_best_candidate_id_invalid")
    return best, near


def _candidate_summaries(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    observations = result.get("observations")
    if not isinstance(observations, list):
        search = result.get("search")
        observations = search.get("observations") if isinstance(search, dict) else None
    if not isinstance(observations, list):
        raise SearchArtifactError("search_observations_required")
    scores: dict[str, list[float]] = {}
    for observation in observations:
        if not isinstance(observation, dict) or observation.get("valid") is not True:
            continue
        candidate_id = observation.get("candidate_id")
        score = observation.get("score")
        if (
            isinstance(candidate_id, str)
            and isinstance(score, (int, float))
            and not isinstance(score, bool)
            and math.isfinite(score)
        ):
            scores.setdefault(candidate_id, []).append(float(score))
    summaries: dict[str, dict[str, Any]] = {}
    for candidate_id, values in scores.items():
        center = float(statistics.median(values))
        deviation = statistics.stdev(values) if len(values) > 1 else None
        cv = deviation / center if deviation is not None and center > 0 else None
        if len(values) >= 5 and cv is not None and cv <= 0.05:
            confidence = "high"
        elif len(values) >= 3 and cv is not None and cv <= 0.10:
            confidence = "moderate"
        else:
            confidence = "low"
        summaries[candidate_id] = {
            "valid_repeats": len(values),
            "median_score": center,
            "minimum_score": min(values),
            "maximum_score": max(values),
            "sample_standard_deviation": deviation,
            "coefficient_of_variation": cv,
            "confidence": confidence,
            "confidence_definition": "descriptive repeatability rating only; not a confidence interval or quality estimate",
        }
    return summaries


def _profile_summary(result: dict[str, Any]) -> dict[str, Any]:
    best, near = _selected_ids(result)
    rows = {row["candidate_id"]: row for row in result["candidates"]}
    scores = _candidate_summaries(result)

    def selected(candidate_id: str) -> dict[str, Any]:
        row = rows[candidate_id]
        return {
            "candidate_id": candidate_id,
            "configuration": {
                key: value
                for key, value in row.items()
                if key not in {"measurements", "failures", "preflight"}
            },
            "preflight": row.get("preflight"),
            "measurement_summary": scores.get(candidate_id),
        }

    return {
        "best": selected(best),
        "alternates": [selected(item) for item in near if item != best],
    }


def _raw_logs(result: dict[str, Any], source_root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    root = source_root.resolve()
    for candidate in result["candidates"]:
        candidate_id = candidate["candidate_id"]
        measurements = candidate.get("measurements", [])
        if not isinstance(measurements, list):
            raise SearchArtifactError("candidate_measurements_must_be_list")
        for measurement in measurements:
            if not isinstance(measurement, dict):
                raise SearchArtifactError("measurement_must_be_object")
            log_value = measurement.get("log")
            if not isinstance(log_value, str) or not log_value:
                raise SearchArtifactError("measurement_raw_log_required")
            path = Path(log_value)
            resolved = (path if path.is_absolute() else root / path).resolve()
            if not resolved.is_relative_to(root) or not resolved.is_file():
                raise SearchArtifactError("measurement_raw_log_missing_or_outside_run")
            repeat = measurement.get("repeat_index")
            if not isinstance(repeat, int) or isinstance(repeat, bool) or repeat < 0:
                raise SearchArtifactError("measurement_repeat_index_invalid")
            stored = f"raw/{hashlib.sha256(candidate_id.encode()).hexdigest()[:12]}-repeat-{repeat}.log"
            records.append(
                {
                    "candidate_id": candidate_id,
                    "repeat_index": repeat,
                    "source_path": resolved.relative_to(root).as_posix(),
                    "stored_path": stored,
                    "sha256": _sha256_file(resolved),
                    "bytes": resolved.stat().st_size,
                    "source_file": resolved,
                }
            )
    if not records:
        raise SearchArtifactError("search_has_no_raw_measurement_logs")
    stored_paths = [item["stored_path"] for item in records]
    if len(stored_paths) != len(set(stored_paths)):
        raise SearchArtifactError("candidate_repeat_raw_log_duplicate")
    return records


def _manifest_digest(manifest: dict[str, Any]) -> str:
    return _sha256_bytes(
        _canonical_bytes(
            {key: value for key, value in manifest.items() if key != "manifest_sha256"}
        )
    )


def _manifest_from_result(
    result: dict[str, Any], source_result_sha256: str, raw_logs: list[dict[str, Any]]
) -> dict[str, Any]:
    identity = search_identity(result)
    identity_sha256 = _sha256_bytes(_canonical_bytes(identity))
    artifact_id = _sha256_bytes(
        _canonical_bytes(
            {
                "search_key": identity_sha256,
                "source_result_sha256": source_result_sha256,
                "raw_logs": [
                    {key: item[key] for key in ("stored_path", "sha256", "bytes")}
                    for item in raw_logs
                ],
            }
        )
    )[:24]
    manifest: dict[str, Any] = {
        "schema": ARTIFACT_SCHEMA,
        "version": 1,
        "artifact_id": artifact_id,
        "search_key": identity_sha256,
        "captured_at_utc": result.get("captured_at_utc"),
        "stored_at_utc": datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
        "source_result_sha256": source_result_sha256,
        "source_result_schema": result["schema"],
        "search_identity": identity,
        "profile_summary": _profile_summary(result),
        "raw_artifacts": [
            {
                key: item[key]
                for key in (
                    "candidate_id",
                    "repeat_index",
                    "stored_path",
                    "sha256",
                    "bytes",
                )
            }
            for item in raw_logs
        ],
    }
    return {**manifest, "manifest_sha256": _manifest_digest(manifest)}


def _replace_log_paths(result: dict[str, Any], raw_logs: list[dict[str, Any]]) -> None:
    path_by_key = {
        (item["candidate_id"], item["repeat_index"]): item["stored_path"]
        for item in raw_logs
    }
    for candidate in result["candidates"]:
        for measurement in candidate.get("measurements", []):
            key = (candidate["candidate_id"], measurement["repeat_index"])
            measurement["log"] = path_by_key[key]


def persist_search_result(result_path: Path, store_root: Path) -> Path:
    """Atomically archive a search result, selected candidates and raw logs."""
    result_path = result_path.resolve()
    result = _load_json(result_path)
    _selected_ids(result)
    identity = search_identity(result)
    raw_logs = _raw_logs(result, result_path.parent)
    source_result_sha = _sha256_file(result_path)
    manifest = _manifest_from_result(result, source_result_sha, raw_logs)
    identity_sha = _sha256_bytes(_canonical_bytes(identity))
    target = store_root.resolve() / identity_sha / manifest["artifact_id"]
    if target.exists():
        verify_search_artifact(target)
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".pending-", dir=target.parent))
    try:
        stored_result = json.loads(json.dumps(result, allow_nan=False))
        _replace_log_paths(stored_result, raw_logs)
        raw_dir = temporary / "raw"
        raw_dir.mkdir()
        for item in raw_logs:
            shutil.copyfile(item["source_file"], temporary / item["stored_path"])
        result_bytes = _canonical_bytes(stored_result) + b"\n"
        (temporary / "result.json").write_bytes(result_bytes)
        manifest["stored_result_sha256"] = _sha256_bytes(result_bytes)
        manifest["manifest_sha256"] = _manifest_digest(
            {key: value for key, value in manifest.items() if key != "manifest_sha256"}
        )
        (temporary / "manifest.json").write_bytes(_canonical_bytes(manifest) + b"\n")
        os.replace(temporary, target)
    except OSError as exc:
        shutil.rmtree(temporary, ignore_errors=True)
        if target.exists():
            verify_search_artifact(target)
            return target
        raise SearchArtifactError("artifact_store_write_failed") from exc
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    verify_search_artifact(target)
    return target


def verify_search_artifact(artifact_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify manifest, search identity, stored result and every referenced log."""
    manifest = _load_json(artifact_dir / "manifest.json")
    if manifest.get("schema") != ARTIFACT_SCHEMA or manifest.get("version") != 1:
        raise SearchArtifactError("artifact_schema_unsupported")
    if manifest.get("manifest_sha256") != _manifest_digest(manifest):
        raise SearchArtifactError("artifact_manifest_sha256_mismatch")
    result_path = artifact_dir / "result.json"
    if _sha256_file(result_path) != manifest.get("stored_result_sha256"):
        raise SearchArtifactError("artifact_result_sha256_mismatch")
    result = _load_json(result_path)
    identity = search_identity(result)
    search_key = _sha256_bytes(_canonical_bytes(identity))
    if search_key != manifest.get("search_key") or identity != manifest.get(
        "search_identity"
    ):
        raise SearchArtifactError("artifact_search_identity_mismatch")
    if result.get("schema") != manifest.get("source_result_schema"):
        raise SearchArtifactError("artifact_result_schema_mismatch")
    _selected_ids(result)
    expected_summary = _profile_summary(result)
    if expected_summary != manifest.get("profile_summary"):
        raise SearchArtifactError("artifact_profile_summary_mismatch")

    references: dict[str, dict[str, Any]] = {}
    raw_artifacts = manifest.get("raw_artifacts")
    if not isinstance(raw_artifacts, list) or not raw_artifacts:
        raise SearchArtifactError("artifact_raw_reference_invalid")
    for raw in raw_artifacts:
        if not isinstance(raw, dict) or any(
            key not in raw
            for key in (
                "candidate_id",
                "repeat_index",
                "stored_path",
                "sha256",
                "bytes",
            )
        ):
            raise SearchArtifactError("artifact_raw_reference_invalid")
        if (
            not isinstance(raw["candidate_id"], str)
            or not isinstance(raw["repeat_index"], int)
            or isinstance(raw["repeat_index"], bool)
            or raw["repeat_index"] < 0
            or not isinstance(raw["stored_path"], str)
            or not raw["stored_path"].startswith("raw/")
            or Path(raw["stored_path"]).is_absolute()
            or ".." in Path(raw["stored_path"]).parts
            or not isinstance(raw["bytes"], int)
            or isinstance(raw["bytes"], bool)
            or raw["bytes"] < 0
            or not isinstance(raw["sha256"], str)
            or not SHA256_RE.fullmatch(raw["sha256"])
        ):
            raise SearchArtifactError("artifact_raw_reference_invalid")
        if raw["stored_path"] in references:
            raise SearchArtifactError("artifact_raw_reference_duplicate")
        references[raw["stored_path"]] = raw
        raw_path = (artifact_dir / raw["stored_path"]).resolve()
        if (
            not raw_path.is_relative_to(artifact_dir.resolve())
            or not raw_path.is_file()
        ):
            raise SearchArtifactError("artifact_raw_log_missing_or_outside_store")
        if raw_path.stat().st_size != raw.get("bytes") or _sha256_file(
            raw_path
        ) != raw.get("sha256"):
            raise SearchArtifactError("artifact_raw_log_sha256_mismatch")
    observed: set[str] = set()
    for candidate in result["candidates"]:
        for measurement in candidate.get("measurements", []):
            path = measurement.get("log") if isinstance(measurement, dict) else None
            if not isinstance(path, str) or path not in references:
                raise SearchArtifactError("artifact_result_raw_reference_missing")
            observed.add(path)
    if observed != set(references):
        raise SearchArtifactError("artifact_raw_reference_set_mismatch")
    source_digest = manifest.get("source_result_sha256")
    if not isinstance(source_digest, str) or not SHA256_RE.fullmatch(source_digest):
        raise SearchArtifactError("artifact_source_result_digest_invalid")
    artifact_id = _sha256_bytes(
        _canonical_bytes(
            {
                "search_key": search_key,
                "source_result_sha256": source_digest,
                "raw_logs": [
                    {key: item[key] for key in ("stored_path", "sha256", "bytes")}
                    for item in raw_artifacts
                ],
            }
        )
    )[:24]
    if artifact_id != manifest.get("artifact_id") or artifact_dir.name != artifact_id:
        raise SearchArtifactError("artifact_id_mismatch")
    if artifact_dir.parent.name != search_key:
        raise SearchArtifactError("artifact_search_key_path_mismatch")
    return manifest, result


def find_artifact(store_root: Path, artifact_id: str) -> Path:
    if not artifact_id or any(char not in "0123456789abcdef" for char in artifact_id):
        raise SearchArtifactError("artifact_id_invalid")
    matches = list(store_root.glob(f"*/{artifact_id}"))
    if len(matches) != 1 or not matches[0].is_dir():
        raise SearchArtifactError("artifact_id_not_found_or_ambiguous")
    return matches[0]


def reuse_search_artifact(
    store_root: Path,
    artifact_id: str,
    output_dir: Path,
    expected: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Copy a verified result and its logs for restart without reevaluation."""
    artifact_dir = find_artifact(store_root, artifact_id)
    manifest, _ = verify_search_artifact(artifact_dir)
    for key, value in (expected or {}).items():
        if manifest["search_identity"].get(key) != value:
            raise SearchArtifactError(f"artifact_identity_mismatch:{key}")
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise SearchArtifactError("reuse_output_path_already_exists")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".reuse-", dir=output_dir.parent))
    try:
        shutil.copyfile(artifact_dir / "manifest.json", temporary / "manifest.json")
        shutil.copyfile(artifact_dir / "result.json", temporary / "result.json")
        shutil.copytree(artifact_dir / "raw", temporary / "raw")
        os.replace(temporary, output_dir)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return {
        "status": "reused",
        "artifact_id": artifact_id,
        "search_key": manifest["search_key"],
        "output": str(output_dir),
        "probes_replayed": 0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    persist = commands.add_parser(
        "persist", help="archive a search result and raw logs"
    )
    persist.add_argument("--result", required=True, type=Path)
    persist.add_argument("--store-root", required=True, type=Path)
    verify = commands.add_parser("verify", help="verify a stored artifact")
    verify.add_argument("--artifact", required=True, type=Path)
    reuse = commands.add_parser(
        "reuse", help="restore an exact artifact without running probes"
    )
    reuse.add_argument("--store-root", required=True, type=Path)
    reuse.add_argument("--artifact-id", required=True)
    reuse.add_argument("--output", required=True, type=Path)
    reuse.add_argument("--hardware-sha256")
    reuse.add_argument("--model-sha256")
    reuse.add_argument("--runtime-binary-sha256")
    reuse.add_argument("--source-commit")
    args = parser.parse_args(argv)
    try:
        if args.command == "persist":
            artifact = persist_search_result(args.result, args.store_root)
            manifest, _ = verify_search_artifact(artifact)
            print(
                json.dumps(
                    {
                        "artifact": str(artifact),
                        "artifact_id": manifest["artifact_id"],
                        "search_key": manifest["search_key"],
                    },
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "verify":
            manifest, result = verify_search_artifact(args.artifact)
            print(
                json.dumps(
                    {
                        "status": "valid",
                        "artifact_id": manifest["artifact_id"],
                        "search_key": manifest["search_key"],
                        "best_candidate_id": _selected_ids(result)[0],
                    },
                    sort_keys=True,
                )
            )
            return 0
        expected = {
            key: value
            for key, value in {
                "hardware_sha256": args.hardware_sha256,
                "model_sha256": args.model_sha256,
                "runtime_binary_sha256": args.runtime_binary_sha256,
                "source_commit": args.source_commit,
            }.items()
            if value is not None
        }
        print(
            json.dumps(
                reuse_search_artifact(
                    args.store_root, args.artifact_id, args.output, expected
                ),
                sort_keys=True,
            )
        )
        return 0
    except (SearchArtifactError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
