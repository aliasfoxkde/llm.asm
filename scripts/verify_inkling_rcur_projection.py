#!/usr/bin/env python3
"""Validate layer-11 BF16 relative-position projections, clipping, and tau."""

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
from verify_inkling_q5_k_full_projection import MODEL_SHA256, load_catalog  # noqa: E402
from verify_inkling_q_clip_trace import parse_named_trace  # noqa: E402

WEIGHT_NAME = "blk.11.attn_rel.weight"
CLIP_NAME = "blk.11.attn_rel_clip.weight"
CALLBACK_NAMES = ("Rcur-11", "Rcur-29", "Rcur-41")
PROMPT = "What is 1 + 1?"
CLIP_THRESHOLD = np.float32(8.0)
LOG_FLOOR = 8192.0
LOG_ALPHA = np.float32(0.10000000149011612)
PROJECTION_TOLERANCE = 2e-4
CLIP_TOLERANCE = 5e-5


def parse_projection_trace(path: Path) -> tuple[dict[str, str], dict[str, np.ndarray]]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            lines = stream.read().splitlines()
    else:
        lines = path.read_text().splitlines()
    if not lines or lines[0] != "format\tinkling-bf16-projection-trace-v1":
        raise ValueError("unsupported BF16 projection trace")
    fields: dict[str, str] = {}
    values: dict[str, np.ndarray] = {}
    for line in lines[1:]:
        key, sep, value = line.partition("\t")
        if not sep or key in fields or key in values:
            raise ValueError("malformed or duplicate BF16 projection field")
        if key.endswith("_hex"):
            values[key] = np.asarray(
                [float.fromhex(item) for item in value.split(",")], dtype=np.float32
            )
        else:
            fields[key] = value
    expected_fields = {
        "prompt",
        "prompt_token_count",
        "weight_name",
        "weight_type_id",
        "requested_occurrence",
        "selected_occurrence",
        "matching_nodes_observed",
        "weight_ne",
        "activation_ne",
        "projection_ne",
    }
    if set(fields) != expected_fields or set(values) != {"activation_hex", "projection_hex"}:
        raise ValueError("BF16 projection trace fields do not match schema")
    return fields, values


def round_f32_to_bf16(values: np.ndarray) -> np.ndarray:
    if values.dtype != np.float32:
        values = np.asarray(values, dtype=np.float32)
    bits = values.view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> 16) & np.uint32(1))
    return np.asarray(((rounded >> 16).astype(np.uint16).astype(np.uint32) << 16).view(np.float32))


def bf16_f32_projection(
    payload: bytes, activation: np.ndarray, rows: int, columns: int
) -> np.ndarray:
    if len(payload) != rows * columns * 2 or activation.shape != (columns,):
        raise ValueError("BF16 matrix payload or activation has an unexpected size")
    # Weight BF16 widens from the high word; GGML's vec_dot_type also rounds F32
    # activations to BF16 using round-to-nearest-even before the BF16 dot product.
    words = np.frombuffer(payload, dtype="<u2").astype(np.uint32) << 16
    weights = words.view(np.float32).reshape(rows, columns)
    activation_bf16 = round_f32_to_bf16(activation)
    products = weights.astype(np.float64) * activation_bf16.astype(np.float64)[None, :]
    return np.asarray(np.sum(products, axis=1, dtype=np.float64), dtype=np.float32)


def clip_rows(projection: np.ndarray, scales: np.ndarray, threshold: np.float32) -> np.ndarray:
    if projection.shape != scales.shape:
        raise ValueError("projection and clip scale shapes must match")
    scaled = np.asarray(projection * scales, dtype=np.float32)
    result = np.empty_like(scaled)
    for row_index, row in enumerate(scaled):
        sum_squares = float(
            np.sum(row.astype(np.float64) * row.astype(np.float64), dtype=np.float64)
        )
        norm = np.float32(math.sqrt(sum_squares))
        denominator = np.maximum(norm, threshold)
        reciprocal = np.float32(np.float32(1.0) / denominator)
        normalized = np.asarray(row * reciprocal, dtype=np.float32)
        result[row_index] = np.asarray(normalized * threshold, dtype=np.float32)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--projection-traces", type=Path, nargs=3, required=True)
    parser.add_argument("--rcur-traces", type=Path, nargs=3, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    projection_traces = [parse_projection_trace(path) for path in args.projection_traces]
    rcur_traces = [parse_named_trace(path) for path in args.rcur_traces]
    catalog = load_catalog()
    weight = catalog.get(WEIGHT_NAME)
    clip = catalog.get(CLIP_NAME)
    if (weight.ggml_type_id, weight.shape, weight.byte_size) != (30, (2304, 384), 1_769_472):
        raise ValueError("BF16 relative-position weight metadata differs from pinned tensor")
    if (clip.ggml_type_id, clip.shape, clip.byte_size) != (0, (16, 24), 1_536):
        raise ValueError("relative-position clip tensor metadata differs from pinned tensor")
    with VerifiedTensorPayloads(catalog, args.model) as reader:
        if reader.source_sha256 != MODEL_SHA256:
            raise ValueError("model SHA256 differs from pinned IQ3_S artifact")
        weight_payload = reader.read_range(WEIGHT_NAME, 0, weight.byte_size)
        clip_payload = reader.read_range(CLIP_NAME, 0, clip.byte_size)
    scales = np.frombuffer(clip_payload, dtype="<f4").astype(np.float32).reshape(24, 16)
    if not np.isfinite(scales).all():
        raise ValueError("relative-position clip scale has non-finite values")

    positions = np.arange(8, dtype=np.float32)
    source_tau = np.asarray(
        1 + LOG_ALPHA * np.log(np.maximum(1, (positions + 1) / LOG_FLOOR)), dtype=np.float32
    )
    if not np.array_equal(source_tau, np.ones(8, dtype=np.float32)):
        raise AssertionError("fixed prompt no longer has identity tau under pinned source formula")

    visit_results = []
    for index, (projection_item, rcur_item) in enumerate(
        zip(projection_traces, rcur_traces, strict=True)
    ):
        projection_fields, projection_values = projection_item
        rcur_fields, rcur_values = rcur_item
        callback_name = CALLBACK_NAMES[index]
        if (
            projection_fields["prompt"],
            projection_fields["prompt_token_count"],
            projection_fields["weight_name"],
            projection_fields["weight_type_id"],
            projection_fields["requested_occurrence"],
            projection_fields["selected_occurrence"],
            projection_fields["matching_nodes_observed"],
            projection_fields["weight_ne"],
            projection_fields["activation_ne"],
            projection_fields["projection_ne"],
        ) != (
            PROMPT,
            "8",
            WEIGHT_NAME,
            "30",
            str(index),
            str(index),
            "3",
            "2304,384,1,1",
            "2304,8,1,1",
            "384,8,1,1",
        ):
            raise ValueError(f"BF16 projection trace contract differs at visit {index}")
        if (
            rcur_fields["tensor_name"] != callback_name
            or rcur_fields["matching_callback_nodes"] != "1"
            or rcur_fields["prompt"] != PROMPT
            or rcur_fields["prompt_token_count"] != "8"
            or rcur_fields["requested_occurrence"] != "0"
            or rcur_fields["selected_occurrence"] != "0"
        ):
            raise ValueError(f"Rcur callback identity differs at visit {index}")
        if (
            rcur_fields["tensor_ne"],
            rcur_fields["input0_ne"],
            rcur_fields["input1_ne"],
            rcur_fields["operation_id"],
        ) != ("16,24,8,1", "16,24,8,1", "1,1,8,1", "6"):
            raise ValueError(f"Rcur callback tensor shape differs at visit {index}")

        activation = projection_values["activation_hex"]
        raw_projection = projection_values["projection_hex"]
        if activation.size != 2304 * 8 or raw_projection.size != 384 * 8:
            raise ValueError(f"BF16 projection value count differs at visit {index}")
        activation_last = activation.reshape(8, 2304)[7]
        upstream_last = raw_projection.reshape(8, 384)[7]
        computed = bf16_f32_projection(weight_payload, activation_last, rows=384, columns=2304)
        projection_error = np.abs(computed - upstream_last)
        if np.any(projection_error > PROJECTION_TOLERANCE):
            raise AssertionError(
                f"BF16xF32 projection mismatch at visit {index}: {projection_error.max()}"
            )

        expected_clip = clip_rows(computed.reshape(24, 16), scales, CLIP_THRESHOLD)
        before_tau = rcur_values["input0_hex"].reshape(8, 24, 16).transpose(1, 2, 0)
        tau = rcur_values["input1_hex"]
        output = rcur_values["output_hex"].reshape(8, 24, 16).transpose(1, 2, 0)
        if tau.size != 8 or not np.array_equal(tau, source_tau):
            raise AssertionError(f"captured Rcur tau differs from source formula at visit {index}")
        tau_error = np.abs(output - before_tau * tau.reshape(1, 1, 8))
        if float(tau_error.max()) != 0:
            raise AssertionError(f"captured Rcur output differs from clipxtau at visit {index}")
        clip_error = np.abs(expected_clip - before_tau[:, :, 7])
        if np.any(clip_error > CLIP_TOLERANCE):
            raise AssertionError(f"Rcur clipping mismatch at visit {index}: {clip_error.max()}")
        visit_results.append(
            {
                "visit_index": index,
                "state_slot": (11, 29, 41)[index],
                "projection_occurrence": index,
                "callback_name": callback_name,
                "projection_trace_sha256": hashlib.sha256(
                    args.projection_traces[index].read_bytes()
                ).hexdigest(),
                "rcur_trace_sha256": hashlib.sha256(
                    args.rcur_traces[index].read_bytes()
                ).hexdigest(),
                "projection_max_absolute_error": float(projection_error.max()),
                "projection_tolerance": PROJECTION_TOLERANCE,
                "clip_max_absolute_error": float(clip_error.max()),
                "clip_tolerance": CLIP_TOLERANCE,
                "tau_max_absolute_error": float(tau_error.max()),
            }
        )

    result = {
        "task": "P1.207",
        "source_revision": "171527522610996f5f0acf12334e185156ca8f44",
        "model_sha256": MODEL_SHA256,
        "bf16_weight_payload_sha256": hashlib.sha256(weight_payload).hexdigest(),
        "clip_payload_sha256": hashlib.sha256(clip_payload).hexdigest(),
        "clip_threshold": float(CLIP_THRESHOLD),
        "tau_source": {
            "floor": LOG_FLOOR,
            "alpha": float(LOG_ALPHA),
            "positions": list(range(8)),
            "identity_for_fixture": True,
        },
        "visits": visit_results,
        "all_three_core_passes_validated": True,
        "relative_bias_or_attention_claim": False,
        "full_runtime_or_performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        "PASS Rcur BF16 projection and clip across slots 11/29/41: "
        + "; ".join(
            f"{row['callback_name']} projection {row['projection_max_absolute_error']:.7g}, "
            f"clip {row['clip_max_absolute_error']:.7g}"
            for row in visit_results
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
