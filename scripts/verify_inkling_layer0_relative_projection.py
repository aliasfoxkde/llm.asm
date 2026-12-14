#!/usr/bin/env python3
"""Validate all layer-0 BF16 relative projections and clipping against the capture."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from verify_inkling_control_projection_capture import parse as parse_q_capture  # noqa: E402
from verify_inkling_layer0_q_projection_capture import read_values as read_q_values  # noqa: E402
from verify_inkling_layer0_relative_projection_capture import parse as parse_capture  # noqa: E402
from verify_inkling_rcur_projection import bf16_f32_projection, clip_rows  # noqa: E402

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
CAPTURE_SHA256 = "421456993055106ce4f9f0053be466152d87119c13911e9c87509fae18600713"
PROJECTION_TOLERANCE = 2e-4
CLIP_TOLERANCE = 5e-5


def read_capture_values(item: dict[str, str]) -> np.ndarray:
    return np.fromiter(
        (float.fromhex(value) for value in item["values_hex"].split(",")), dtype=np.float32
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--weight-payload", type=Path, required=True)
    parser.add_argument("--clip-payload", type=Path, required=True)
    parser.add_argument("--payload-manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    capture_hash = hashlib.sha256(args.capture.read_bytes()).hexdigest()
    if capture_hash != CAPTURE_SHA256:
        raise ValueError("capture hash differs from P1.341 accepted trace")
    capture_header, records = parse_capture(args.capture)
    if capture_header != {
        "source_revision": "171527522610996f5f0acf12334e185156ca8f44",
        "prompt": "What is 1 + 1?",
        "prompt_token_count": "8",
        "rcur_callback": "Rcur-0",
        "visit": "0",
    }:
        raise ValueError("capture source or prompt identity differs")
    if set(records) != {"relative_projection_input", "relative_projection_output", "rcur_output"}:
        raise ValueError("capture tensor role set differs")

    manifest = json.loads(args.payload_manifest.read_text())
    if manifest.get("model_sha256") != MODEL_SHA256:
        raise ValueError("payload manifest is not bound to the pinned model")
    payload_descriptors = manifest.get("tensors", {})
    payloads: dict[str, bytes] = {}
    expected = {
        "blk.0.attn_rel.weight": (args.weight_payload, 30, [2304, 384], 1_769_472),
        "blk.0.attn_rel_clip.weight": (args.clip_payload, 0, [16, 24], 1_536),
    }
    for name, (path, type_id, shape, size) in expected.items():
        descriptor = payload_descriptors.get(name, {})
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if (
            descriptor.get("type_id"),
            descriptor.get("shape"),
            descriptor.get("bytes"),
            descriptor.get("sha256"),
        ) != (type_id, shape, size, digest) or len(payload) != size:
            raise ValueError(f"payload bytes or descriptor differ from pinned tensor: {name}")
        payloads[name] = payload

    input_values = read_capture_values(records["relative_projection_input"])
    raw_values = read_capture_values(records["relative_projection_output"])
    rcur_values = read_capture_values(records["rcur_output"])
    if (input_values.size, raw_values.size, rcur_values.size) != (2304 * 8, 384 * 8, 16 * 24 * 8):
        raise ValueError("capture value counts differ from the pinned dimensions")
    if not all(np.isfinite(values).all() for values in (input_values, raw_values, rcur_values)):
        raise ValueError("capture has non-finite values")

    q_capture = ROOT / "docs/history/evidence/2026-12-07-p1-332-layer0-q-projection.tsv.gz"
    q_metadata, q_visits = parse_q_capture(q_capture)
    if q_metadata.get("source_revision") != "171527522610996f5f0acf12334e185156ca8f44":
        raise ValueError("P1.332 Q input reference has different source ancestry")
    q_input = read_q_values(q_visits["0"]["q_projection_input"])
    if q_input.size != input_values.size or not np.array_equal(q_input.ravel(), input_values):
        raise AssertionError("relative projection input differs from shared layer-0 Q input")

    weight = payloads["blk.0.attn_rel.weight"]
    clip_payload = payloads["blk.0.attn_rel_clip.weight"]
    scales = np.frombuffer(clip_payload, dtype="<f4").reshape(24, 16)
    activation_by_token = input_values.reshape(8, 2304)
    observed_projection = raw_values.reshape(8, 384)
    observed_rcur = rcur_values.reshape(8, 24, 16)
    computed_projection = np.stack(
        [
            bf16_f32_projection(weight, activation, rows=384, columns=2304)
            for activation in activation_by_token
        ]
    )
    projection_error = np.abs(computed_projection - observed_projection)
    if np.any(projection_error > PROJECTION_TOLERANCE):
        raise AssertionError(f"BF16xF32 projection mismatch: {float(projection_error.max())}")

    computed_rcur = np.stack(
        [clip_rows(token.reshape(24, 16), scales, np.float32(8.0)) for token in computed_projection]
    )
    clip_error = np.abs(computed_rcur - observed_rcur)
    if np.any(clip_error > CLIP_TOLERANCE):
        raise AssertionError(f"relative-position clipping mismatch: {float(clip_error.max())}")

    result = {
        "task": "P1.342",
        "model_sha256": MODEL_SHA256,
        "capture_sha256": capture_hash,
        "shared_input_matches_p1_332_bitwise": True,
        "weight_payload_sha256": hashlib.sha256(weight).hexdigest(),
        "clip_payload_sha256": hashlib.sha256(clip_payload).hexdigest(),
        "projection_outputs": int(observed_projection.size),
        "projection_max_absolute_error": float(projection_error.max()),
        "projection_tolerance": PROJECTION_TOLERANCE,
        "clipped_outputs": int(observed_rcur.size),
        "clip_max_absolute_error": float(clip_error.max()),
        "clip_tolerance": CLIP_TOLERANCE,
        "all_eight_tokens_validated": True,
        "assembly_parity_claim": False,
        "full_attention_or_performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS P1.342 BF16 projection {observed_projection.size} values, "
        f"clip {observed_rcur.size} values; max errors "
        f"{result['projection_max_absolute_error']:.7g}, {result['clip_max_absolute_error']:.7g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
