#!/usr/bin/env python3
"""Verify source ancestry and tensor contracts in the pinned layer-0 V capture."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from verify_inkling_control_projection_capture import parse
from verify_inkling_layer0_q_projection_capture import (
    MODEL_SHA256,
    SOURCE_REVISION,
    read_values,
)

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_ROLES = {
    "v_projection_input": ("f32", (2304, 8, 1, 1)),
    "v_projection_output": ("f32", (1024, 8, 1, 1)),
    "vcur_output": ("f32", (128, 8, 8, 1)),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(capture: Path, expected_capture_sha256: str | None) -> dict:
    if expected_capture_sha256 and sha256(capture) != expected_capture_sha256:
        raise ValueError("compressed V capture hash differs from the pinned artifact")
    metadata, visits = parse(capture)
    if metadata != {
        "format": "inkling-layer0-v-projection-v1",
        "source_revision": SOURCE_REVISION,
        "prompt": "What is 1 + 1?",
        "prompt_token_count": "8",
        "vcur_callback": "Vcur-0",
        "v_input_norm_weight": "blk.0.attn_norm.weight",
    } or set(visits) != {"0"}:
        raise ValueError("V capture format, source, prompt or visit differs")
    visit = visits["0"]
    if set(visit) != set(EXPECTED_ROLES):
        raise ValueError(
            "layer-0 SWA V-input normalization path differs from the pinned no-message path"
        )
    for role, (type_name, shape) in EXPECTED_ROLES.items():
        item = visit[role]
        if (
            item.get("type") != type_name
            or tuple(int(x) for x in item["shape"].split(",")) != shape
        ):
            raise ValueError(f"{role} type or dimensions differ")
        values = read_values(item)
        if not np.isfinite(values).all():
            raise ValueError(f"{role} contains non-finite values")

    activation = visit["v_projection_input"]
    projection = visit["v_projection_output"]
    vcur = visit["vcur_output"]
    if activation.get("op") != "MUL" or activation.get("source1_name") != "blk.0.attn_norm.weight":
        raise ValueError("V projection input is not the learned layer-0 SWA normalization output")
    if (
        projection.get("op") != "MUL_MAT"
        or projection.get("source0_name") != "blk.0.attn_v.weight"
        or projection.get("source1_name") != activation.get("node_name")
    ):
        raise ValueError("captured raw V projection source ancestry differs")
    if vcur.get("node_name") != "Vcur-0" or vcur.get("op") != "RMS_NORM":
        raise ValueError("post-convolution V RMSNorm callback identity differs")
    input_values = read_values(activation).reshape(-1)
    projection_values = read_values(projection).reshape(-1)
    q_capture = ROOT / "docs/history/evidence/2026-12-07-p1-332-layer0-q-projection.tsv.gz"
    q_metadata, q_visits = parse(q_capture)
    q_visit = q_visits.get("0", {})
    q_input = q_visit.get("q_projection_input", {})
    q_rms = q_visit.get("attention_rms_output", {})
    if (
        q_metadata.get("source_revision") != SOURCE_REVISION
        or activation.get("node_name") != q_input.get("node_name")
        or activation.get("source0_name") != q_rms.get("node_name")
        or not np.array_equal(input_values, read_values(q_input).reshape(-1))
    ):
        raise AssertionError(
            "captured V input does not alias the pinned shared Q/SWA normalized input"
        )
    return {
        "task": "P1.338",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "capture_sha256": sha256(capture),
        "normalization_weight": metadata["v_input_norm_weight"],
        "normalization_path": "layer-0 is sliding-window attention; on the initial no-message prompt V aliases the shared attention-normalized input",
        "v_input_aliases_p1_332_q_input_node_and_values": True,
        "projection_tensor": "blk.0.attn_v.weight",
        "projection_type": "Q5_K",
        "projection_shape": [2304, 1024],
        "input_shape": [2304, 8],
        "raw_projection_output_shape": [1024, 8],
        "post_convolution_vcur_shape": [128, 8, 8],
        "input_values": int(input_values.size),
        "raw_projection_values": int(projection_values.size),
        "input_sha256": hashlib.sha256(input_values.tobytes()).hexdigest(),
        "raw_projection_output_sha256": hashlib.sha256(projection_values.tobytes()).hexdigest(),
        "all_capture_roles_finite": True,
        "projection_operator_parity_claim": False,
        "full_runtime_claim": False,
        "gpu_or_performance_claim": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--capture-sha256")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.capture, args.capture_sha256)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS P1.338 pinned layer-0 V input, raw Q5_K projection and Vcur capture")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
