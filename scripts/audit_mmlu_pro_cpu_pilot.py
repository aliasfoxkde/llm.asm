#!/usr/bin/env python3
"""Audit saved MMLU-Pro pilot responses without calculating any scores."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from run_mmlu_pro_cpu_pilot import (
    ARM_IDS,
    load_items,
    prediction_is_available,
    prompt_for,
    run_settings,
    sha256_file,
)

RUN_FORMAT = "p0-19b-cpu-mmlu-pro-run-v1"
EXPECTED_CPU_AFFINITY = "0-5"
PINNED_ARM_ORDER = (
    "qwen4_iq3_xxs_pi_agent_v2",
    "qwen4_iq3_xxs_base",
    "inkling_iq3_s_base",
)
PINNED_ARM_ORDER_SEED = 42
PINNED_DATASET_SHA256 = (
    "e4e09750e7ab2c69054d6684de163c8fe9f136922e2eafc34bc941f3410ff75f"
)
PINNED_RUNNER_SHA256 = (
    "338f77a5ddd7798487df87bf5438c324ff998da34106b552ebe0a917ed7d4f4d"
)
PINNED_SERVER_SHA256 = (
    "d36a431a030b9828bd9208f102f5dda367e10f58709693f9f418d0f023a46eba"
)
PINNED_SOURCE_REVISION = "72a780e6a6b5e64aee96379f67765760003d7948"
PINNED_ARTIFACT_BASENAME_SHA256 = {
    "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf": "187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d",
    "Qwen4-35B-A3B-ngram-BF16.gguf": "7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49",
    "Qwen4-35B-A3B-Pi-Agent-v2-LoRA-F16.gguf": "60e8210a52ea7fb179b1a6449bf54a0f45d83e1d7344539887be03f1e584826e",
    "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf": "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb",
}


def audit_response_bytes(
    raw: bytes, arm: str, items: list[dict[str, Any]], path: str
) -> dict[str, Any]:
    """Validate one immutable byte snapshot, ignoring only an incomplete tail."""
    last_newline = raw.rfind(b"\n")
    if raw and last_newline != len(raw) - 1:
        complete_bytes = raw[: last_newline + 1] if last_newline >= 0 else b""
        trailing_bytes = len(raw) - len(complete_bytes)
    else:
        complete_bytes = raw
        trailing_bytes = 0

    expected = {item["id"]: item for item in items}
    seen: set[int] = set()
    lines = complete_bytes.splitlines()
    error = None
    for line_number, line in enumerate(lines, 1):
        try:
            record = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError):
            error = f"invalid JSON at {path}:{line_number}"
            break
        if not isinstance(record, dict):
            error = f"response row is not an object at {path}:{line_number}"
            break

        item_id = record.get("id")
        item = expected.get(item_id)
        if item is None or item_id in seen:
            error = f"unknown or duplicate question ID at {path}:{line_number}"
            break
        seen.add(item_id)
        if (
            record.get("arm") != arm
            or record.get("prompt") != prompt_for(item)
            or record.get("gold") != item["answer"]
        ):
            error = f"arm, prompt or gold mismatch at {path}:{line_number}"
            break

        raw_response = record.get("raw_response")
        choices = (
            raw_response.get("choices") if isinstance(raw_response, dict) else None
        )
        first_choice = choices[0] if isinstance(choices, list) and choices else None
        finish_reason = (
            first_choice.get("finish_reason")
            if isinstance(first_choice, dict)
            else None
        )
        prediction = record.get("prediction")
        expected_correct = prediction == record.get("gold")
        if (
            finish_reason != "stop"
            or record.get("request_error") is not None
            or record.get("valid") is not True
            or not prediction_is_available(prediction, len(item["options"]))
            or record.get("correct") is not expected_correct
        ):
            error = f"response integrity failure at {path}:{line_number}"
            break

    return {
        "rows": len(lines),
        "all_rows_valid": error is None,
        "snapshot_complete": trailing_bytes == 0,
        "trailing_bytes": trailing_bytes,
        "error": error,
    }


def audit_run(
    output_dir: Path, dataset_path: Path, runner_path: Path
) -> dict[str, Any]:
    manifest_path = output_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise TypeError("run manifest must be a JSON object")
    if manifest.get("format") != RUN_FORMAT:
        raise ValueError("run manifest format does not match the pinned pilot")
    if manifest.get("status") not in {"running", "complete"}:
        raise ValueError("run manifest status must be running or complete")

    dataset_hash = sha256_file(dataset_path)
    if (
        dataset_hash != PINNED_DATASET_SHA256
        or manifest.get("dataset_sha256") != dataset_hash
    ):
        raise ValueError("dataset hash does not match the pinned pilot")
    runner_hash = sha256_file(runner_path)
    if (
        runner_hash != PINNED_RUNNER_SHA256
        or manifest.get("runner_sha256") != runner_hash
    ):
        raise ValueError("runner hash does not match the run manifest")
    if manifest.get("server_sha256") != PINNED_SERVER_SHA256:
        raise ValueError("server hash does not match the pinned pilot")
    artifact_hashes = manifest.get("artifact_sha256")
    valid_artifact_map = isinstance(artifact_hashes, dict) and all(
        isinstance(path, str) and path for path in artifact_hashes
    )
    observed_artifacts = (
        {Path(path).name: digest for path, digest in artifact_hashes.items()}
        if valid_artifact_map
        else {}
    )
    if (
        not valid_artifact_map
        or len(artifact_hashes) != len(PINNED_ARTIFACT_BASENAME_SHA256)
        or observed_artifacts != PINNED_ARTIFACT_BASENAME_SHA256
    ):
        raise ValueError("artifact hashes do not match the pinned pilot")
    if manifest.get("source_revision") != PINNED_SOURCE_REVISION:
        raise ValueError("source revision does not match the pinned pilot")
    if (
        manifest.get("items") != 100
        or manifest.get("cpu_affinity") != EXPECTED_CPU_AFFINITY
    ):
        raise ValueError("item count or CPU affinity does not match the pinned pilot")
    if manifest.get("cuda_visible_devices") != "empty":
        raise ValueError("run manifest does not prove CPU-only visibility")
    if manifest.get("settings") != run_settings(4096, 8192):
        raise ValueError("run settings do not match protocol v7")
    arm_order = manifest.get("arm_order")
    if (
        arm_order != list(PINNED_ARM_ORDER)
        or manifest.get("arm_order_seed") != PINNED_ARM_ORDER_SEED
    ):
        raise ValueError("run manifest arm order does not match the three pinned arms")

    items = load_items(dataset_path, PINNED_DATASET_SHA256)
    arms: dict[str, dict[str, Any]] = {}
    for arm in ARM_IDS:
        response_path = output_dir / arm / "responses.jsonl"
        raw = response_path.read_bytes() if response_path.is_file() else b""
        arm_result = audit_response_bytes(raw, arm, items, str(response_path))
        arm_result["expected"] = len(items)
        arm_result["response_sha256"] = hashlib.sha256(raw).hexdigest()
        arm_result["file_exists"] = response_path.is_file()
        arms[arm] = arm_result

    integrity_ok = all(
        result["all_rows_valid"] and result["snapshot_complete"]
        for result in arms.values()
    )
    complete = (
        manifest["status"] == "complete"
        and integrity_ok
        and all(result["rows"] == result["expected"] for result in arms.values())
    )
    return {
        "format": "p0-19b-cpu-mmlu-pro-integrity-audit-v1",
        "captured_utc": datetime.now(UTC).isoformat(),
        "status": manifest["status"],
        "pilot_pid": manifest.get("pilot_pid"),
        "runner_sha256": runner_hash,
        "server_sha256": PINNED_SERVER_SHA256,
        "dataset_sha256": dataset_hash,
        "integrity_ok": integrity_ok,
        "complete": complete,
        "scored": False,
        "aggregate": None,
        "arms": arms,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--runner",
        type=Path,
        default=Path(__file__).with_name("run_mmlu_pro_cpu_pilot.py"),
    )
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="return failure unless all three arms have 100 valid responses",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = audit_run(args.output, args.dataset, args.runner)
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        print(json.dumps({"error": str(error)}, sort_keys=True), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["integrity_ok"]:
        return 1
    if args.require_complete and not result["complete"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
