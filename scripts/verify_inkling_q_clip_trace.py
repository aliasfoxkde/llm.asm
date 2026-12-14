#!/usr/bin/env python3
"""Verify Qcur captures against raw Q5_K projections and the pinned source equation."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from inkling_tensor_views import VerifiedTensorPayloads  # noqa: E402
from test_inkling_all_q5_projections import parse_trace as parse_projection_trace  # noqa: E402
from verify_inkling_q5_k_full_projection import load_catalog  # noqa: E402

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
PROMPT = "What is 1 + 1?"
Q_WEIGHT = "blk.11.attn_q.weight"
Q_CLIP = "blk.11.attn_q_clip.weight"
QCUR_NAMES = ("Qcur-11", "Qcur-29", "Qcur-41")
THRESHOLD = np.float32(22.627416610717773)
LOG_FLOOR = 8192.0
LOG_ALPHA = np.float32(0.10000000149011612)
TOLERANCE = 5e-5


def parse_named_trace(path: Path) -> tuple[dict[str, str], dict[str, np.ndarray]]:
    opener = gzip.open if path.suffix == ".gz" else Path.open
    if path.suffix == ".gz":
        with opener(path, "rt") as stream:
            lines = stream.read().splitlines()
    else:
        lines = path.read_text().splitlines()
    if not lines or lines[0] != "format\tinkling-named-tensor-trace-v1":
        raise ValueError("unsupported named tensor trace format")
    fields: dict[str, str] = {}
    values: dict[str, np.ndarray] = {}
    for line in lines[1:]:
        key, sep, value = line.partition("\t")
        if not sep or key in fields or key in values:
            raise ValueError("malformed or duplicate named tensor trace field")
        if key.endswith("_hex"):
            values[key] = np.asarray(
                [float.fromhex(item) for item in value.split(",")], dtype=np.float32
            )
        else:
            fields[key] = value
    expected_fields = {
        "prompt",
        "prompt_token_count",
        "tensor_name",
        "requested_occurrence",
        "selected_occurrence",
        "matching_callback_nodes",
        "operation_id",
        "tensor_ne",
        "input0_ne",
        "input1_ne",
    }
    if set(fields) != expected_fields or set(values) != {"input0_hex", "input1_hex", "output_hex"}:
        raise ValueError("named tensor trace fields do not match the versioned schema")
    return fields, values


def clip_projection(projection: np.ndarray, scales: np.ndarray) -> np.ndarray:
    if projection.shape != (3072,) or scales.shape != (24, 128):
        raise ValueError("Q projection or clip weights have an unexpected shape")
    scaled = np.asarray(projection.reshape(24, 128) * scales, dtype=np.float32)
    result = np.empty_like(scaled)
    for head, row in enumerate(scaled):
        sum_squares = float(
            np.sum(row.astype(np.float64) * row.astype(np.float64), dtype=np.float64)
        )
        norm = np.float32(math.sqrt(sum_squares))
        denominator = np.maximum(norm, THRESHOLD)
        reciprocal = np.float32(np.float32(1.0) / denominator)
        result[head] = np.asarray(
            np.asarray(row * reciprocal, dtype=np.float32) * THRESHOLD, dtype=np.float32
        )
    return result.reshape(3072)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--projection-trace", type=Path, required=True)
    parser.add_argument("--qcur-traces", type=Path, nargs=3, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    header, projections = parse_projection_trace(args.projection_trace)
    traces = [parse_named_trace(path) for path in args.qcur_traces]
    if header["prompt"] != PROMPT:
        raise ValueError("projection prompt differs from the pinned fixture")
    for expected_name, (fields, _) in zip(QCUR_NAMES, traces, strict=True):
        if fields["prompt"] != PROMPT or int(fields["prompt_token_count"]) != 8:
            raise ValueError("Qcur prompt differs from the pinned eight-token fixture")
        if (
            fields["tensor_name"] != expected_name
            or fields["requested_occurrence"] != "0"
            or fields["selected_occurrence"] != "0"
            or fields["matching_callback_nodes"] != "1"
        ):
            raise ValueError(f"Qcur trace does not uniquely identify {expected_name}")
        if (
            fields["tensor_ne"] != "128,24,8,1"
            or fields["input0_ne"] != "128,24,8,1"
            or fields["input1_ne"] != "1,1,8,1"
            or fields["operation_id"] != "6"
        ):
            raise ValueError(
                f"{expected_name} type, shape, or operation differs from pinned source path"
            )

    q_records = [record for record in projections if record["weight_name"] == Q_WEIGHT]
    if len(q_records) != 3 or [record["weight_ggml_type_id"] for record in q_records] != ["13"] * 3:
        raise ValueError("P1.174 must contain exactly three Q5_K layer-11 Q projection records")
    catalog = load_catalog()
    clip_view = catalog.get(Q_CLIP)
    if (
        clip_view.ggml_type_id != 0
        or clip_view.shape != (128, 24)
        or clip_view.byte_size != 128 * 24 * 4
    ):
        raise ValueError("pinned Q clip tensor metadata differs from F32 [128,24]")
    with VerifiedTensorPayloads(catalog, args.model) as reader:
        if reader.source_sha256 != MODEL_SHA256:
            raise ValueError("source model SHA256 differs from the pinned IQ3_S artifact")
        clip_payload = reader.read_range(Q_CLIP, 0, clip_view.byte_size)
    scales = np.frombuffer(clip_payload, dtype="<f4").astype(np.float32).reshape(24, 128)
    if not np.isfinite(scales).all():
        raise ValueError("Q clip tensor contains non-finite values")

    source_tau = np.asarray(
        1 + LOG_ALPHA * np.log(np.maximum(1, (np.arange(8, dtype=np.float32) + 1) / LOG_FLOOR)),
        dtype=np.float32,
    )
    if not np.array_equal(source_tau, np.ones(8, dtype=np.float32)):
        raise AssertionError(
            "fixture positions no longer have identity tau under the pinned formula"
        )

    occurrence_results = []
    for occurrence, (record, (fields, captured)) in enumerate(zip(q_records, traces, strict=True)):
        raw = np.asarray(
            [float.fromhex(value) for value in record["projection_hex"].split(",")],
            dtype=np.float32,
        )
        if raw.size != 3072 or int(record["captured_token_count"]) != 8:
            raise ValueError("P1.174 Q projection dimensions differ from pinned Q weight")
        input0, tau, output = (
            captured[name] for name in ("input0_hex", "input1_hex", "output_hex")
        )
        if input0.size != 24 * 128 * 8 or output.size != 24 * 128 * 8 or tau.size != 8:
            raise ValueError("captured Qcur values differ from tensor shapes")
        # GGML dimensions are [head_dim, head, token, 1], with head_dim contiguous.
        input0 = input0.reshape(8, 24, 128).transpose(1, 2, 0)
        output = output.reshape(8, 24, 128).transpose(1, 2, 0)
        tau_error = np.abs(tau - source_tau)
        output_error = np.abs(output - input0 * tau.reshape(1, 1, 8))
        if not np.array_equal(tau, source_tau):
            raise AssertionError(f"{fields['tensor_name']} tau differs from pinned source formula")
        if float(output_error.max()) != 0.0:
            raise AssertionError(
                f"{fields['tensor_name']} differs from source F32 tau multiplication"
            )
        expected = clip_projection(raw, scales)
        actual = input0[:, :, 7].reshape(3072)
        error = np.abs(expected - actual)
        occurrence_results.append(
            {
                "projection_occurrence": occurrence,
                "callback_name": fields["tensor_name"],
                "raw_projection_sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
                "expected_clip_max_absolute_error": float(error.max()),
                "tau_max_absolute_error": float(tau_error.max()),
                "output_vs_clip_times_tau_max_absolute_error": float(output_error.max()),
                "matches_captured_qcur": bool(np.all(error <= TOLERANCE)),
            }
        )
    matches = [
        item["projection_occurrence"]
        for item in occurrence_results
        if item["matches_captured_qcur"]
    ]
    if matches != [0, 1, 2]:
        raise AssertionError(
            f"Qcur callbacks must match all three raw Q projection occurrences; got {matches}"
        )

    result = {
        "task": "P1.205",
        "pinned_llama_cpp_revision": "171527522610996f5f0acf12334e185156ca8f44",
        "model_sha256": MODEL_SHA256,
        "projection_trace_sha256": hashlib.sha256(args.projection_trace.read_bytes()).hexdigest(),
        "qcur_trace_sha256": [
            hashlib.sha256(path.read_bytes()).hexdigest() for path in args.qcur_traces
        ],
        "q_clip_tensor": {
            "name": Q_CLIP,
            "ggml_type_id": 0,
            "shape": [128, 24],
            "payload_sha256": hashlib.sha256(clip_payload).hexdigest(),
        },
        "qcur_callback_names": list(QCUR_NAMES),
        "matching_callback_nodes_observed_per_name": [
            int(fields["matching_callback_nodes"]) for fields, _ in traces
        ],
        "clip_threshold": float(THRESHOLD),
        "clip_comparison_tolerance": TOLERANCE,
        "tau_source": {
            "log_floor": LOG_FLOOR,
            "alpha": float(LOG_ALPHA),
            "positions": list(range(8)),
            "identity_for_fixture": True,
        },
        "projection_occurrence_results": occurrence_results,
        "all_three_core_passes_captured": True,
        "full_inkling_runtime_claim": False,
        "quality_claim": False,
        "performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        "PASS Qcur source equation across three passes: "
        + "; ".join(
            f"{item['callback_name']} error {item['expected_clip_max_absolute_error']:.7g}"
            for item in occurrence_results
        )
        + "; tau is identity for positions 0..7"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
