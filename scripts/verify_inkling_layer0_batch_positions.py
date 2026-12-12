#!/usr/bin/env python3
"""Explain the layer-0 mismatch caused by omitted extended-batch positions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from test_inkling_all_q6_projections import parse_trace
from verify_inkling_layer0_output_projection import parse_capture

SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
PRIOR_TRACE_SHA256 = "26a1e8f6214473e14d2454ddbdeb02e72d94240ae326f069248759bbe899ee73"
REPLAY_CAPTURE_BINARY_SHA256 = "1eb54b64664c853de900fcf128cf60221d3650222df03937bc53d9f67e8f1316"


def values(text: str) -> np.ndarray:
    return np.fromiter((float.fromhex(value) for value in text.split(",")), dtype=np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-trace", type=Path, required=True)
    parser.add_argument("--prior-validation", type=Path, required=True)
    parser.add_argument("--legacy-replay", type=Path, required=True)
    parser.add_argument("--zero-position-capture", type=Path, required=True)
    parser.add_argument("--positioned-capture", type=Path, required=True)
    parser.add_argument("--batch-source", type=Path, required=True)
    parser.add_argument("--batch-header", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    prior_validation = json.loads(args.prior_validation.read_text())
    if (
        prior_validation.get("model_sha256") != MODEL_SHA256
        or prior_validation.get("pinned_llama_cpp_revision") != SOURCE_REVISION
        or prior_validation.get("trace_sha256") != PRIOR_TRACE_SHA256
        or hashlib.sha256(args.prior_trace.read_bytes()).hexdigest() != PRIOR_TRACE_SHA256
    ):
        raise ValueError("P1.177 trace/model/source identity differs")
    _, prior_records = parse_trace(args.prior_trace)
    _, replay_records = parse_trace(args.legacy_replay)
    prior = next(row for row in prior_records if row["weight_name"] == "blk.0.attn_output.weight")
    replay = next(row for row in replay_records if row["weight_name"] == "blk.0.attn_output.weight")
    prior_x, replay_x = values(prior["activation_hex"]), values(replay["activation_hex"])
    prior_y, replay_y = values(prior["projection_hex"]), values(replay["projection_hex"])
    if (
        prior["captured_token_count"] != "8"
        or replay["captured_token_count"] != "8"
        or prior["weight_ggml_type_id"] != "14"
        or replay["weight_ggml_type_id"] != "14"
    ):
        raise ValueError("legacy replay is not the same layer-0 Q6_K fixed-prompt use")
    replay_x_error = float(np.max(np.abs(prior_x - replay_x)))
    replay_y_error = float(np.max(np.abs(prior_y - replay_y)))
    if replay_x_error > 5e-6 or replay_y_error > 1e-6:
        raise AssertionError("legacy llama_batch_get_one replay differs from P1.177")

    zero_meta, zero_stages = parse_capture(args.zero_position_capture)
    positioned_meta, positioned_stages = parse_capture(args.positioned_capture)
    if zero_meta.get("position_ids") is not None:
        raise ValueError(
            "the preserved zero-position capture unexpectedly claims explicit positions"
        )
    if positioned_meta.get("position_ids") != "0,1,2,3,4,5,6,7":
        raise ValueError("corrected extended-batch capture is missing sequential position IDs")
    zero_x = zero_stages["projection_input"]["values"].reshape(8, 3072)[-1]
    positioned_x = positioned_stages["projection_input"]["values"].reshape(8, 3072)[-1]
    zero_error = float(np.max(np.abs(prior_x - zero_x)))
    corrected_error = float(np.max(np.abs(prior_x - positioned_x)))
    if zero_error < 1e-2 or corrected_error > 5e-6:
        raise AssertionError(
            "zero-position cause or corrected same-position join was not reproduced"
        )

    batch_source = args.batch_source.read_text()
    batch_header = args.batch_header.read_text()
    required_source_text = (
        "// position is left undefined; call set_token_pos() before decoding",
        "// auto-generate position from the first seq_id",
    )
    if (
        any(fragment not in batch_source for fragment in required_source_text)
        or "pos = {0, 0, 0, 0}" not in batch_header
    ):
        raise ValueError(
            "pinned extended/legacy batch position semantics differ from reviewed source"
        )

    result = {
        "task": "P1.370",
        "result": "PASS omitted llama_batch_ext positions caused zero-position capture drift",
        "source_revision": SOURCE_REVISION,
        "model_sha256": MODEL_SHA256,
        "p1177_trace_sha256": PRIOR_TRACE_SHA256,
        "zero_position_capture_sha256": hashlib.sha256(
            args.zero_position_capture.read_bytes()
        ).hexdigest(),
        "positioned_capture_sha256": hashlib.sha256(
            args.positioned_capture.read_bytes()
        ).hexdigest(),
        "legacy_replay_capture_sha256": hashlib.sha256(args.legacy_replay.read_bytes()).hexdigest(),
        "legacy_replay_binary_sha256": REPLAY_CAPTURE_BINARY_SHA256,
        "batch_source_sha256": hashlib.sha256(args.batch_source.read_bytes()).hexdigest(),
        "batch_header_sha256": hashlib.sha256(args.batch_header.read_bytes()).hexdigest(),
        "legacy_replay_activation_max_absolute_error_vs_p1177": replay_x_error,
        "legacy_replay_projection_max_absolute_error_vs_p1177": replay_y_error,
        "zero_position_activation_max_absolute_error_vs_p1177": zero_error,
        "explicit_position_activation_max_absolute_error_vs_p1177": corrected_error,
        "position_ids": [0, 1, 2, 3, 4, 5, 6, 7],
        "batch_api_source_semantics_confirmed": True,
        "full_runtime_claim": False,
        "performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS P1.370; legacy/replay error {replay_x_error:.7g}, corrected error {corrected_error:.7g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
