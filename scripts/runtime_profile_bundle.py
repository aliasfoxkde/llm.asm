#!/usr/bin/env python3
"""Export and revalidate portable, provenance-bound measured runtime profiles."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from runtime_config_cli import (
    canonical_digest,
    combine_calibrations,
    file_sha256,
    fingerprint_errors,
    read_json,
    recommend_profile,
)

BUNDLE_SCHEMA = "llm.asm.runtime-profile-bundle-v1"
IMPORT_SCHEMA = "llm.asm.runtime-profile-import-v1"


class ProfileBundleError(ValueError):
    """Raised when an exported profile bundle cannot be trusted or replayed."""


def _decode_sources(bundle: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    sources = bundle.get("calibration_sources")
    if not isinstance(sources, list) or not sources:
        raise ProfileBundleError("calibration_sources_missing")
    documents: list[dict[str, Any]] = []
    hashes: list[str] = []
    for entry in sources:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("sha256"), str)
            or not isinstance(entry.get("json_utf8_base64"), str)
        ):
            raise ProfileBundleError("calibration_source_invalid")
        try:
            raw = base64.b64decode(entry["json_utf8_base64"], validate=True)
        except ValueError as exc:
            raise ProfileBundleError("calibration_source_encoding_invalid") from exc
        if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise ProfileBundleError("calibration_source_sha256_mismatch")
        try:
            document = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ProfileBundleError("calibration_source_encoding_invalid") from exc
        if not isinstance(document, dict):
            raise ProfileBundleError("calibration_source_root_invalid")
        documents.append(document)
        hashes.append(entry["sha256"])
    return documents, hashes


def _bundle_payload(bundle: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in bundle.items() if key != "bundle_sha256"}


def verify_bundle(bundle: dict[str, Any]) -> tuple[dict[str, Any], str]:
    if bundle.get("schema") != BUNDLE_SCHEMA or bundle.get("version") != 1:
        raise ProfileBundleError("bundle_schema_or_version_invalid")
    if not isinstance(bundle.get("source_revision"), str) or not bundle["source_revision"].strip():
        raise ProfileBundleError("bundle_source_revision_invalid")
    if not isinstance(bundle.get("created_at_utc"), str):
        raise ProfileBundleError("bundle_timestamp_invalid")
    recorded = bundle.get("bundle_sha256")
    if not isinstance(recorded, str) or canonical_digest(_bundle_payload(bundle)) != recorded:
        raise ProfileBundleError("bundle_sha256_mismatch")
    documents, hashes = _decode_sources(bundle)
    combined, combined_digest = combine_calibrations(documents, hashes)
    if combined_digest != bundle.get("calibration_sha256"):
        raise ProfileBundleError("bundle_calibration_digest_mismatch")
    return combined, combined_digest


def export_profile_bundle(
    *,
    config: dict[str, Any],
    calibration_sources: list[bytes],
    hardware_doc: dict[str, Any],
    model_doc: dict[str, Any],
    physical_gates: dict[str, bool],
    verified_model_sha256: str | None,
    cpu_binary_sha256: str | None,
    gpu_binary_sha256: str | None,
    visible_gpu_uuids: list[str] | None,
    source_revision: str,
    created_at_utc: str | None = None,
) -> dict[str, Any]:
    documents = []
    source_entries = []
    source_hashes = []
    for raw in calibration_sources:
        try:
            document = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ProfileBundleError("calibration_source_json_invalid") from exc
        if not isinstance(document, dict):
            raise ProfileBundleError("calibration_source_root_invalid")
        digest = hashlib.sha256(raw).hexdigest()
        documents.append(document)
        source_hashes.append(digest)
        source_entries.append(
            {"sha256": digest, "json_utf8_base64": base64.b64encode(raw).decode("ascii")}
        )
    combined, combined_digest = combine_calibrations(documents, source_hashes)
    recommendation = recommend_profile(
        config=config,
        calibration=combined,
        hardware_doc=hardware_doc,
        model_doc=model_doc,
        physical_gates=physical_gates,
        verified_model_sha256=verified_model_sha256,
        cpu_binary_sha256=cpu_binary_sha256,
        gpu_binary_sha256=gpu_binary_sha256,
        visible_gpu_uuids=visible_gpu_uuids,
        calibration_sha256=combined_digest,
    )
    if recommendation["status"] != "selected":
        raise ProfileBundleError("no_eligible_profile_to_export")
    if not isinstance(source_revision, str) or not source_revision.strip():
        raise ProfileBundleError("source_revision_required")
    timestamp = created_at_utc or datetime.now(timezone.utc).replace(
        microsecond=0
    ).isoformat().replace("+00:00", "Z")
    bundle: dict[str, Any] = {
        "schema": BUNDLE_SCHEMA,
        "version": 1,
        "created_at_utc": timestamp,
        "source_revision": source_revision,
        "config": config,
        "hardware_fingerprint": hardware_doc,
        "model_fingerprint": model_doc,
        "calibration_sources": source_entries,
        "calibration_sha256": combined_digest,
        "runtime_binaries": {"cpu_sha256": cpu_binary_sha256, "gpu_sha256": gpu_binary_sha256},
        "recommendation": recommendation,
    }
    bundle["bundle_sha256"] = canonical_digest(bundle)
    return bundle


def import_profile_bundle(
    bundle: dict[str, Any],
    *,
    hardware_doc: dict[str, Any],
    model_doc: dict[str, Any],
    model_file: Path,
    physical_gates: dict[str, bool],
    cpu_binary_sha256: str | None,
    gpu_binary_sha256: str | None,
    visible_gpu_uuids: list[str] | None,
) -> dict[str, Any]:
    combined, calibration_digest = verify_bundle(bundle)
    config = bundle.get("config")
    old_hardware = bundle.get("hardware_fingerprint")
    old_model = bundle.get("model_fingerprint")
    binaries = bundle.get("runtime_binaries")
    if (
        not isinstance(config, dict)
        or not isinstance(old_hardware, dict)
        or not isinstance(old_model, dict)
        or not isinstance(binaries, dict)
    ):
        raise ProfileBundleError("bundle_provenance_invalid")
    identity_errors = fingerprint_errors(hardware_doc, model_doc)
    if identity_errors:
        raise ProfileBundleError("import_fingerprint_invalid:" + ";".join(identity_errors))
    reasons = []
    old_hardware_fingerprints = old_hardware.get("fingerprints")
    old_model_fingerprints = old_model.get("fingerprints")
    current_hardware_fingerprints = hardware_doc.get("fingerprints")
    current_model_fingerprints = model_doc.get("fingerprints")
    if not all(
        isinstance(value, dict)
        for value in (
            old_hardware_fingerprints,
            old_model_fingerprints,
            current_hardware_fingerprints,
            current_model_fingerprints,
        )
    ):
        raise ProfileBundleError("bundle_fingerprint_shape_invalid")
    assert isinstance(old_hardware_fingerprints, dict)
    assert isinstance(old_model_fingerprints, dict)
    assert isinstance(current_hardware_fingerprints, dict)
    assert isinstance(current_model_fingerprints, dict)
    old_hardware_sha = old_hardware_fingerprints.get("hardware_sha256")
    old_model_sha = old_model_fingerprints.get("model_sha256")
    if current_hardware_fingerprints.get("hardware_sha256") != old_hardware_sha:
        reasons.append("hardware_fingerprint_mismatch")
    if current_model_fingerprints.get("model_sha256") != old_model_sha:
        reasons.append("model_fingerprint_mismatch")
    model_config = config.get("model")
    if (
        not isinstance(model_config, dict)
        or not model_file.is_file()
        or file_sha256(model_file) != model_config.get("sha256")
    ):
        reasons.append("model_file_sha256_mismatch")
    if cpu_binary_sha256 != binaries.get("cpu_sha256"):
        reasons.append("cpu_runtime_binary_sha256_mismatch")
    if gpu_binary_sha256 != binaries.get("gpu_sha256"):
        reasons.append("gpu_runtime_binary_sha256_mismatch")
    recorded_recommendation = bundle.get("recommendation")
    if (
        not isinstance(recorded_recommendation, dict)
        or recorded_recommendation.get("status") != "selected"
    ):
        raise ProfileBundleError("bundle_recommendation_invalid")
    if reasons:
        return {
            "schema": IMPORT_SCHEMA,
            "status": "ineligible",
            "bundle_sha256": bundle["bundle_sha256"],
            "calibration_sha256": calibration_digest,
            "selected_profile": None,
            "suggested_config": None,
            "rejection_reasons": reasons,
            "application": "not_applied",
        }

    imported_config = json.loads(json.dumps(config))
    imported_config["model"]["path"] = str(model_file)
    replay = recommend_profile(
        config=imported_config,
        calibration=combined,
        hardware_doc=hardware_doc,
        model_doc=model_doc,
        physical_gates=physical_gates,
        verified_model_sha256=file_sha256(model_file),
        cpu_binary_sha256=cpu_binary_sha256,
        gpu_binary_sha256=gpu_binary_sha256,
        visible_gpu_uuids=visible_gpu_uuids,
        calibration_sha256=calibration_digest,
    )
    if replay.get("status") != "selected":
        return {
            "schema": IMPORT_SCHEMA,
            "status": "ineligible",
            "bundle_sha256": bundle["bundle_sha256"],
            "calibration_sha256": calibration_digest,
            "selected_profile": None,
            "suggested_config": None,
            "rejection_reasons": ["profile_failed_current_capability_or_gate_validation"],
            "revalidation": replay,
            "application": "not_applied",
        }
    if replay["selected_profile"]["profile_id"] != recorded_recommendation["selected_profile"].get(
        "profile_id"
    ):
        return {
            "schema": IMPORT_SCHEMA,
            "status": "ineligible",
            "bundle_sha256": bundle["bundle_sha256"],
            "calibration_sha256": calibration_digest,
            "selected_profile": None,
            "suggested_config": None,
            "rejection_reasons": ["selected_profile_changed_on_import"],
            "revalidation": replay,
            "application": "not_applied",
        }
    return {
        "schema": IMPORT_SCHEMA,
        "status": "eligible",
        "bundle_sha256": bundle["bundle_sha256"],
        "calibration_sha256": calibration_digest,
        "selected_profile": replay["selected_profile"],
        "suggested_config": replay["suggested_config"],
        "rejection_reasons": [],
        "revalidation": replay,
        "application": "not_applied",
    }


def _visible_uuids(args: argparse.Namespace) -> list[str] | None:
    if args.visible_gpu_uuid:
        return args.visible_gpu_uuid  # type: ignore[no-any-return]
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        return None
    return [item for item in os.environ["CUDA_VISIBLE_DEVICES"].split(",") if item]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser(
        "export", help="bundle a validated measured recommendation and its provenance"
    )
    export.add_argument("--config", required=True, type=Path)
    export.add_argument("--hardware", required=True, type=Path)
    export.add_argument("--model-fingerprint", required=True, type=Path)
    export.add_argument("--calibration", required=True, action="append", type=Path)
    export.add_argument("--cpu-binary", required=True, type=Path)
    export.add_argument("--gpu-binary", type=Path)
    export.add_argument("--physical-gates", type=Path)
    export.add_argument("--visible-gpu-uuid", action="append", default=[])
    export.add_argument("--source-revision", required=True)
    imp = commands.add_parser(
        "import", help="revalidate an exported bundle against local artifacts and capabilities"
    )
    imp.add_argument("--bundle", required=True, type=Path)
    imp.add_argument("--hardware", required=True, type=Path)
    imp.add_argument("--model-fingerprint", required=True, type=Path)
    imp.add_argument("--model-file", required=True, type=Path)
    imp.add_argument("--cpu-binary", required=True, type=Path)
    imp.add_argument("--gpu-binary", type=Path)
    imp.add_argument("--physical-gates", type=Path)
    imp.add_argument("--visible-gpu-uuid", action="append", default=[])
    args = parser.parse_args(argv)
    try:
        hardware = read_json(args.hardware)
        model = read_json(args.model_fingerprint)
        gates = read_json(args.physical_gates) if args.physical_gates else {}
        if any(not isinstance(value, bool) for value in gates.values()):
            raise ProfileBundleError("physical_gate_values_must_be_boolean")
        cpu_hash = file_sha256(args.cpu_binary) if args.cpu_binary.is_file() else None
        gpu_hash = (
            file_sha256(args.gpu_binary) if args.gpu_binary and args.gpu_binary.is_file() else None
        )
        visible = _visible_uuids(args)
        if args.command == "export":
            config = read_json(args.config)
            model_path = Path(config["model"]["path"])
            if not model_path.is_absolute():
                model_path = Path.cwd() / model_path
            bundle = export_profile_bundle(
                config=config,
                calibration_sources=[path.read_bytes() for path in args.calibration],
                hardware_doc=hardware,
                model_doc=model,
                physical_gates=gates,
                verified_model_sha256=file_sha256(model_path) if model_path.is_file() else None,
                cpu_binary_sha256=cpu_hash,
                gpu_binary_sha256=gpu_hash,
                visible_gpu_uuids=visible,
                source_revision=args.source_revision,
            )
            print(json.dumps(bundle, indent=2, sort_keys=True))
            return 0
        bundle = read_json(args.bundle)
        result = import_profile_bundle(
            bundle,
            hardware_doc=hardware,
            model_doc=model,
            model_file=args.model_file,
            physical_gates=gates,
            cpu_binary_sha256=cpu_hash,
            gpu_binary_sha256=gpu_hash,
            visible_gpu_uuids=visible,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["status"] == "eligible" else 2
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        print(json.dumps({"status": "invalid", "errors": [str(exc)]}, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
