#!/usr/bin/env python3
"""Validate layer-4 FLASH_ATTN_EXT against an independent dense F64 oracle."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from verify_inkling_flash_attn import (
    MODEL_SHA256,
    SOURCE_REVISION,
    _tensor,
    parse_capture,
    sha256_file,
)
from verify_inkling_layer4_kv_conv import parse_stage as parse_kv_stage
from verify_inkling_layer4_kv_conv import read_capture as read_kv_capture
from verify_inkling_layer4_relative_logits import (
    capture_content_sha256,
)
from verify_inkling_layer4_relative_logits import (
    parse_stage as parse_relative_stage,
)
from verify_inkling_layer4_relative_logits import (
    read_capture as read_relative_capture,
)

SOURCE_FILE_SHA256 = "bd12e7d43fa1854de1545097524575e100fa5ad9b803c30afe701d7bcb65bce8"


def dense_reference(visit: dict[str, object]) -> np.ndarray:
    tensors = visit["tensors"]

    def tensor(name: str) -> np.ndarray:
        record = tensors.get(name)  # type: ignore[attr-defined]
        if record is None:
            raise ValueError(f"missing captured {name} tensor")
        return np.asarray(record["values"].reshape(tuple(reversed(record["shape"]))))

    query = tensor("query").astype(np.float64)
    key = tensor("key").astype(np.float64)
    value = tensor("value").astype(np.float64)
    mask = tensor("mask").astype(np.float64)
    sink = tensor("sink").astype(np.float64).reshape(-1)
    relative_logits = tensor("relative_bias").astype(np.float64)
    indices = tensor("relative_indices")
    _, query_heads, query_tokens, query_dim = query.shape
    _, kv_heads, key_length, key_dim = key.shape
    if key_dim != query_dim or query_heads % kv_heads:
        raise ValueError("Q/K/V head dimensions differ from the grouped-query contract")
    if mask.shape != (1, 1, query_tokens, key_length):
        raise ValueError("attention mask shape differs from key cache length")
    if indices.shape != (1, 1, query_tokens, key_length):
        raise ValueError("relative-position index shape differs from key cache length")
    if relative_logits.shape != (1, query_tokens, query_heads, 1025):
        raise ValueError("table-minus-sink shape differs from Q heads and tokens")

    query = query[0]
    key = key[0]
    value = value[0]
    mask = mask[0, 0]
    relative_logits = relative_logits[0]
    indices = indices[0, 0]
    scale = np.float32(float.fromhex(visit["scale_hex"]))  # type: ignore[arg-type]
    max_bias = float.fromhex(visit["max_bias_hex"])  # type: ignore[arg-type]
    softcap = np.float32(float.fromhex(visit["logit_softcap_hex"]))  # type: ignore[arg-type]
    if max_bias != 0.0 or softcap != 0.0:
        raise ValueError("dense reference currently requires zero ALiBi bias and softcap")
    if sink.size != query_heads:
        raise ValueError("flash sink width differs from query head count")
    if np.any((indices < 0) | (indices >= 1025)):
        raise ValueError("relative-position indices exceed table bounds")

    result = np.zeros((query_tokens, query_heads, query_dim), dtype=np.float64)
    grouped_heads = query_heads // kv_heads
    for token in range(query_tokens):
        for head in range(query_heads):
            kv_head = head // grouped_heads
            logits = (key[kv_head] @ query[head, token]) * float(scale)
            logits += mask[token] + relative_logits[token, head, indices[token]]
            valid = np.isfinite(mask[token])
            if not np.any(valid):
                maximum = float(sink[head])
            else:
                maximum = max(float(np.max(logits[valid])), float(sink[head]))
            weights = np.zeros(key_length, dtype=np.float64)
            weights[valid] = np.exp(logits[valid] - maximum)
            sink_weight = math.exp(float(sink[head]) - maximum)
            denominator = float(np.sum(weights)) + sink_weight
            result[token, head] = (weights @ value[kv_head]) / denominator
    return result.astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--relative-capture", type=Path, required=True)
    parser.add_argument("--relative-validation", type=Path, required=True)
    parser.add_argument("--kv-capture", type=Path, required=True)
    parser.add_argument("--kv-validation", type=Path, required=True)
    parser.add_argument("--model-graph-source", type=Path, required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--capture-source-sha256", required=True)
    parser.add_argument("--capture-binary-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=5e-4)
    args = parser.parse_args()
    if args.model_sha256 != MODEL_SHA256:
        raise ValueError("model SHA-256 differs from the pinned Inkling artifact")
    model_source_hash = sha256_file(args.model_graph_source)
    if model_source_hash != SOURCE_FILE_SHA256:
        raise ValueError("pinned Inkling2 graph source differs")

    metadata, visits = parse_capture(args.capture)
    if metadata.get("format") != "inkling-layer4-flash-attn-capture-v1" or (
        metadata.get("source_revision") != SOURCE_REVISION
        or metadata.get("prompt_token_count") != "8"
        or metadata.get("position_ids") != "0,1,2,3,4,5,6,7"
    ):
        raise ValueError("layer-4 flash capture prompt or source identity differs")
    if len(visits) != 1:
        raise ValueError(f"expected one layer-4 flash visit, found {len(visits)}")
    visit = visits[0]
    relative_validation = json.loads(args.relative_validation.read_text(encoding="utf-8"))
    if relative_validation.get("task") != "P1.424" or relative_validation.get(
        "capture_sha256"
    ) != capture_content_sha256(args.relative_capture):
        raise ValueError("P1.424 relative-logit capture identity differs")
    _, relative_fields = read_relative_capture(args.relative_capture)
    relative_bias = parse_relative_stage(
        "layer4_table_minus_sink", relative_fields["layer4_table_minus_sink"]
    )
    kv_validation = json.loads(args.kv_validation.read_text(encoding="utf-8"))
    if kv_validation.get("task") != "P1.422" or kv_validation.get(
        "capture_sha256"
    ) != capture_content_sha256(args.kv_capture):
        raise ValueError("P1.422 K/V capture identity differs")
    _, kv_fields = read_kv_capture(args.kv_capture)
    if visit.get("callback_requests") != "48" or visit.get("callback_observations") != "48":
        raise ValueError("layer-4 FLASH_ATTN_EXT callback coverage differs")
    tensors = visit["tensors"]
    required = (
        "relative_table",
        "learned_sink",
        "relative_bias",
        "query",
        "key",
        "value",
        "mask",
        "sink",
        "relative_indices",
        "output",
    )
    if any(name not in tensors for name in required):
        raise ValueError("one or more required layer-4 attention operands are missing")
    query_shape = tensors["query"]["shape"]
    key_shape = tensors["key"]["shape"]
    if (
        query_shape != (128, 8, 24, 1)
        or key_shape[0] != 128
        or key_shape[2:] != (8, 1)
        or tensors["value"]["shape"] != key_shape
    ):
        raise ValueError("layer-4 Q/K/V shapes differ from the SWA grouped-query contract")
    key_length = key_shape[1]
    if key_length < 8:
        raise ValueError("layer-4 key cache is shorter than the captured prompt")
    if tensors["relative_bias"]["values"].reshape(-1).tolist() != relative_bias:
        raise ValueError("flash relative-bias input differs from P1.424 table-minus-sink")
    query = tensors["query"]["values"].reshape(query_shape[2], query_shape[1], query_shape[0])
    qcur = np.asarray(
        parse_relative_stage("layer4_qcur", relative_fields["layer4_qcur"]),
        dtype=np.float32,
    ).reshape(8, 24, 128)
    if not np.array_equal(query, qcur.transpose(1, 0, 2)):
        raise ValueError("flash query differs from the positioned P1.424 Q transform")
    valid_mask = np.isfinite(tensors["mask"]["values"].reshape(1, 1, 8, key_length)[0, 0])
    cache_quantization_errors = {}
    for kind in ("k", "v"):
        layer_output = parse_kv_stage(
            f"layer4_{kind}_output",
            kv_fields[f"layer4_{kind}_output"],
            (128, 8, 8, 1),
        )
        cache = tensors["key" if kind == "k" else "value"]
        if cache["type"] != "f16":
            raise ValueError(f"flash {kind.upper()} cache is not the pinned F16 type")
        cache_values = cache["values"].reshape(8, key_length, 128)
        source_values = np.asarray(layer_output, dtype=np.float32).reshape(8, 8, 128)
        source_f16 = source_values.astype(np.float16).astype(np.float32)
        maximum_error = 0.0
        for head in range(8):
            for position in range(8):
                if not valid_mask[:, position].any():
                    continue
                difference = np.abs(cache_values[head, position] - source_f16[position, head])
                maximum_error = max(maximum_error, float(np.max(difference)))
            if np.any(cache_values[head, 8:] != 0.0):
                raise ValueError(f"flash {kind.upper()} unused initial cache is nonzero")
        if maximum_error != 0.0:
            raise ValueError(f"flash {kind.upper()} F16 cache differs from P1.422")
        cache_quantization_errors[kind] = maximum_error
    value_shape = tensors["value"]["shape"]
    mask_shape = tensors["mask"]["shape"]
    index_shape = tensors["relative_indices"]["shape"]
    if (
        query_shape != (128, 8, 24, 1)
        or key_shape[0] != 128
        or (key_shape[2:] != (8, 1) or value_shape != key_shape)
    ):
        raise ValueError("layer-4 Q/K/V shapes differ from the SWA grouped-query contract")
    if mask_shape != (key_length, 8, 1, 1) or index_shape != mask_shape:
        raise ValueError("layer-4 mask/index dimensions differ from the K/V cache")
    if tensors["relative_table"]["shape"] != (1025, 24, 8, 1) or (
        tensors["relative_bias"]["shape"] != (1025, 24, 8, 1)
        or tensors["learned_sink"]["shape"] != (1, 24, 8, 1)
        or tensors["sink"]["shape"] != (24, 1, 1, 1)
        or tensors["output"]["shape"] != (128, 24, 8, 1)
    ):
        raise ValueError("layer-4 relative table, sink, or output shape differs")
    for name in required:
        values = tensors[name]["values"]
        if name == "mask":
            if np.isposinf(values).any():
                raise ValueError("attention mask contains positive infinity")
        elif name != "relative_indices" and not np.isfinite(values).all():
            raise ValueError(f"attention tensor {name} contains non-finite values")
    zero_sink = _tensor(visit, "sink", "f32", (24, 1, 1, 1))
    if not np.array_equal(zero_sink, np.zeros_like(zero_sink)):
        raise ValueError("fused attention's explicit zero sink is nonzero")
    table = _tensor(visit, "relative_table", "f32", (1025, 24, 8, 1))[0]
    learned_sink = _tensor(visit, "learned_sink", "f32", (1, 24, 8, 1))[0]
    relative_bias = _tensor(visit, "relative_bias", "f32", (1025, 24, 8, 1))[0]
    subtraction_error = float(np.max(np.abs(table - learned_sink - relative_bias)))
    if subtraction_error != 0.0:
        raise ValueError(f"table-minus-sink mismatch: {subtraction_error}")
    scale = float.fromhex(visit["scale_hex"])
    expected_scale = float(np.float32(1.0 / math.sqrt(128.0)))
    if not math.isclose(scale, expected_scale, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"flash attention scale differs: {scale}")
    if int(visit["flash_precision"]) != 10:
        raise ValueError("flash precision mode differs from the pinned CPU oracle")

    actual = _tensor(visit, "output", "f32", (128, 24, 8, 1))[0]
    expected = dense_reference(visit)
    error = np.abs(actual - expected)
    max_error = float(np.max(error))
    mean_error = float(np.mean(error))
    if max_error > args.atol:
        raise ValueError(f"layer-4 fused attention differs from dense F64: {max_error}")
    result = {
        "task": "P1.426",
        "result": "PASS layer-4 FLASH_ATTN_EXT vs independent dense F64 reference",
        "model_sha256": args.model_sha256,
        "source_revision": SOURCE_REVISION,
        "model_graph_source_sha256": model_source_hash,
        "capture_sha256": capture_content_sha256(args.capture),
        "relative_capture_sha256": capture_content_sha256(args.relative_capture),
        "kv_capture_sha256": capture_content_sha256(args.kv_capture),
        "capture_source_sha256": args.capture_source_sha256,
        "capture_binary_sha256": args.capture_binary_sha256,
        "position_ids": list(range(8)),
        "visit_index": 0,
        "state_slot": 0,
        "flash_node": visit["flash_node"],
        "key_cache_length": key_length,
        "callback_requests": 48,
        "callback_observations": 48,
        "output_elements": int(actual.size),
        "attention_max_absolute_error": max_error,
        "attention_mean_absolute_error": mean_error,
        "absolute_tolerance": args.atol,
        "relative_table_sink_subtraction_max_absolute_error": subtraction_error,
        "initial_f16_cache_rounding_max_absolute_error": cache_quantization_errors,
        "explicit_zero_sink_exact": True,
        "full_runtime_claim": False,
        "performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"PASS P1.426; layer-4 fused attention max error {max_error:.6g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
