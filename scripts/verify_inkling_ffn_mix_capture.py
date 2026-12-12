#!/usr/bin/env python3
"""Verify layer-11 FFN score, softmax, and weighted mix against F64 references."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
EMBEDDING = 2304
STATE_COUNT = 3
TOKENS = 8
TOLERANCES = {"score": 2e-4, "probabilities": 2e-6, "mix_output": 2e-4}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_trace(path: Path) -> tuple[dict[str, str], dict[str, dict]]:
    opener = gzip.open if path.suffix == ".gz" else open
    metadata: dict[str, str] = {}
    tensors: dict[str, dict] = {}
    current: dict | None = None
    with opener(path, "rt") as stream:
        if next(stream, "").rstrip("\n") != "format\tinkling-ffn-mix-capture-v1":
            raise ValueError("trace format mismatch")
        for line_number, line in enumerate(stream, 2):
            key, separator, value = line.rstrip("\n").partition("\t")
            if not separator:
                raise ValueError(f"malformed line {line_number}")
            if key == "role":
                if value in tensors:
                    raise ValueError(f"duplicate role {value}")
                current = tensors[value] = {}
            elif current is None:
                metadata[key] = value
            elif key == "values_hex":
                current["values"] = np.fromiter(
                    (float.fromhex(item) for item in value.split(",")), dtype=np.float32
                )
            else:
                current[key] = value
    return metadata, tensors


def validate(model: Path, trace: Path) -> dict:
    if sha256_file(model) != MODEL_SHA256:
        raise ValueError("model hash mismatch")
    metadata, tensors = parse_trace(trace)
    if metadata.get("source_revision") != SOURCE_REVISION:
        raise ValueError("source revision mismatch")
    if (
        metadata.get("prompt_token_count") != "8"
        or metadata.get("graph_index") != "11"
        or metadata.get("state_slot") != "11"
    ):
        raise ValueError("prompt or visit mapping mismatch")
    if metadata.get("query_tensor") != "blk.11.ffn_res_query.weight":
        raise ValueError("query tensor mismatch")
    if not math.isclose(
        float(metadata.get("score_scale", "nan")),
        1 / math.sqrt(EMBEDDING),
        rel_tol=0,
        abs_tol=1e-16,
    ):
        raise ValueError("score scale mismatch")
    if set(tensors) != {
        "normalized_state_stack",
        "query",
        "score_node_buffer_after_softmax",
        "probabilities",
        "mix_output",
    }:
        raise ValueError("captured tensor roles differ")
    if metadata.get("score_softmax_data_alias") != "true":
        raise ValueError("expected in-place score/softmax storage alias")

    shapes = {
        "normalized_state_stack": (EMBEDDING, STATE_COUNT, TOKENS, 1),
        "query": (EMBEDDING, 1, 1, 1),
        "score_node_buffer_after_softmax": (STATE_COUNT, 1, TOKENS, 1),
        "probabilities": (STATE_COUNT, 1, TOKENS, 1),
        "mix_output": (1, EMBEDDING, TOKENS, 1),
    }
    values = {}
    for role, expected_shape in shapes.items():
        tensor = tensors[role]
        if (
            tensor.get("type") != "f32"
            or tuple(map(int, tensor.get("shape", "").split(","))) != expected_shape
        ):
            raise ValueError(f"type/shape mismatch for {role}")
        if tensor.get("values") is None or tensor["values"].size != math.prod(expected_shape):
            raise ValueError(f"value count mismatch for {role}")
        values[role] = tensor["values"]

    states = (
        values["normalized_state_stack"].reshape(TOKENS, STATE_COUNT, EMBEDDING).astype(np.float64)
    )
    query = values["query"].astype(np.float64)
    score_reference = np.einsum("tse,e->ts", states, query)
    scaled_scores = score_reference / math.sqrt(EMBEDDING)
    stable = scaled_scores - np.max(scaled_scores, axis=1, keepdims=True)
    exp_scores = np.exp(stable)
    probability_reference = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
    mix_reference = np.einsum("ts,tse->te", probability_reference, states)

    if not np.array_equal(values["score_node_buffer_after_softmax"], values["probabilities"]):
        raise ValueError("score node buffer differs from in-place softmax output")

    references = {
        "probabilities": probability_reference.reshape(-1),
        "mix_output": mix_reference.reshape(-1),
    }
    metrics = {}
    for role, reference in references.items():
        actual = values[role].astype(np.float64)
        max_error = float(np.max(np.abs(actual - reference)))
        if max_error > TOLERANCES[role]:
            raise AssertionError(f"{role} reference mismatch: max {max_error} > {TOLERANCES[role]}")
        metrics[role] = {
            "elements": int(actual.size),
            "max_abs_error": max_error,
            "tolerance": TOLERANCES[role],
        }
    probability_sums = values["probabilities"].reshape(TOKENS, STATE_COUNT).sum(axis=1)
    metrics["probabilities"]["max_sum_to_one_error"] = float(np.max(np.abs(probability_sums - 1)))
    if metrics["probabilities"]["max_sum_to_one_error"] > TOLERANCES["probabilities"]:
        raise AssertionError("softmax probabilities do not sum to one")

    return {
        "task": "P1.221",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "visit": {"graph_index": 11, "state_slot": 11, "tokens": TOKENS, "states": STATE_COUNT},
        "reference": "independent NumPy F64 dot, stable softmax, and weighted-state sum over captured F32 stack/query",
        "metrics": metrics,
        "validated": [
            "independent F64 score/scale/softmax probability reference",
            "weighted mix output",
        ],
        "score_matmul_raw_output_directly_captured": False,
        "score_softmax_storage_alias_observed": True,
        "excluded": [
            "RMS-normalized stack construction",
            "cross-pass control",
            "other visits",
            "FFN/MoE",
            "full runtime",
        ],
        "full_runtime_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.model, args.trace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS layer-11 FFN mix score/softmax/weighted output against F64 references")


if __name__ == "__main__":
    main()
