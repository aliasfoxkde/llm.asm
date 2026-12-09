#!/usr/bin/env python3
"""Validate the layer-3 FFN mixer against independent source-ordered oracles."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

from verify_inkling_layer3_output_projection import (
    parse_capture_stages,
    sha256_file as sha256,
)

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
MODEL_SOURCE_SHA256 = "bd12e7d43fa1854de1545097524575e100fa5ad9b803c30afe701d7bcb65bce8"
WIDTH = 2304
TOKENS = 8
SHAPES = {
    "ffn_input": (WIDTH, TOKENS, 1, 1),
    "mix_state_raw_0": (WIDTH, 1, TOKENS, 1),
    "mix_state_raw_1": (WIDTH, 1, TOKENS, 1),
    "mix_scores": (2, 1, TOKENS, 1),
    "mix_states": (WIDTH, 2, TOKENS, 1),
    "mix_queries": (WIDTH, 1, TOKENS, 1),
    "mix_probabilities": (2, 1, TOKENS, 1),
    "mix_output": (1, WIDTH, TOKENS, 1),
    "mix_reshaped": (WIDTH, TOKENS, 1, 1),
    "ffn_norm_input": (WIDTH, TOKENS, 1, 1),
    "ffn_norm_output": (WIDTH, TOKENS, 1, 1),
    "ffn_norm_weight": (WIDTH, 1, 1, 1),
    "ffn_norm_scaled_output": (WIDTH, TOKENS, 1, 1),
}
SOURCE_FRAGMENTS = (
    "ggml_tensor * states = mix_stack({cur});",
    "states = ggml_concat(ctx0, mix_stack(blocks), states, 1);",
    "ggml_tensor * scores = ggml_mul_mat(ctx0, states, queries);",
    "scores = ggml_soft_max_ext(ctx0, scores, nullptr, 1.0f/sqrtf(n_embd), 0.0f);",
    "return ggml_mul_mat(ctx0, scores, ggml_cont(ctx0, ggml_transpose(ctx0, states)));",
    "ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, list.back(), n_embd, 1, n_tokens), 1e-6f)",
    "cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def capture_content_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_trace(path: Path) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    metadata: dict[str, str] = {}
    stages: dict[str, dict[str, str]] = {}
    current_stage: dict[str, str] | None = None
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        lines = source.read().splitlines()
    index = 0
    while index < len(lines):
        key, separator, value = lines[index].partition("\t")
        if not separator:
            raise ValueError("malformed trace metadata")
        if key == "stage":
            current_stage = {}
            stages[value] = current_stage
        elif current_stage is not None and key in {
            "node",
            "type",
            "shape",
            "values_hex",
        }:
            current_stage[key] = value
        elif key:
            metadata[key] = value
        index += 1
    return metadata, stages


def parse_values(stage: dict[str, str], name: str) -> list[float]:
    vals = [float.fromhex(item) for item in stage["values_hex"].split(",")]
    if not all(math.isfinite(item) for item in vals):
        raise ValueError(f"non-finite values in {name}")
    return vals


def rms(values: list[float], offset: int) -> list[float]:
    row = values[offset : offset + WIDTH]
    scale = 1.0 / math.sqrt(sum(value * value for value in row) / WIDTH + 1e-6)
    return [value * scale for value in row]


def softmax(scores: list[float]) -> list[float]:
    maximum = max(scores)
    exps = [math.exp(value - maximum) for value in scores]
    total = sum(exps)
    return [value / total for value in exps]


def max_error(expected: list[float], actual: list[float]) -> float:
    return max(abs(a - b) for a, b in zip(expected, actual, strict=True))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--ffn-input-capture", type=Path, required=True)
    parser.add_argument("--ffn-input-validation", type=Path, required=True)
    parser.add_argument("--model-graph-source", type=Path, required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--capture-source-sha256", required=True)
    parser.add_argument("--capture-binary-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.model_sha256 != MODEL_SHA256:
        raise ValueError("model hash differs from pinned artifact")
    source_hash = sha256(args.model_graph_source)
    if source_hash != MODEL_SOURCE_SHA256:
        raise ValueError("upstream model graph source hash differs")
    source = args.model_graph_source.read_text(encoding="utf-8")
    if any(fragment not in source for fragment in SOURCE_FRAGMENTS):
        raise ValueError(
            "upstream mixer/normalization source differs from pinned formulas"
        )

    metadata, stages = read_trace(args.capture)
    required_metadata = {
        "format": "inkling-layer3-ffn-mix-v1",
        "source_revision": SOURCE_REVISION,
        "prompt": "What is 1 + 1?",
        "prompt_token_count": "8",
        "position_ids": "0,1,2,3,4,5,6,7",
        "visit": "0",
        "slot": "0",
        "query_weight": "blk.3.ffn_res_query.weight",
        "norm_weight": "blk.3.ffn_norm.weight",
        "mix_state_current_source_node": "ffn_inp-3 (reshaped)",
    }
    if any(metadata.get(key) != value for key, value in required_metadata.items()):
        raise ValueError("trace provenance, positions or tensor ancestry differs")
    if not metadata.get("mix_state_prior_source_node", "").endswith(" (reshaped)"):
        raise ValueError("prior FFN mixer state is not a reshaped block output")
    if set(stages) != set(SHAPES):
        raise ValueError(f"stage inventory mismatch: {sorted(stages)}")
    arrays: dict[str, list[float]] = {}
    for name, expected_shape in SHAPES.items():
        stage = stages[name]
        shape = tuple(int(part) for part in stage["shape"].split(","))
        if stage["type"] != "f32" or shape != expected_shape:
            raise ValueError(f"unexpected {name} type/shape: {stage['type']} {shape}")
        arrays[name] = parse_values(stage, name)
        if len(arrays[name]) != math.prod(expected_shape):
            raise ValueError(f"incorrect value count for {name}")

    errors: dict[str, float] = {}
    expected_states: list[float] = []
    prior_state = arrays["mix_state_raw_0"]
    current_state = arrays["mix_state_raw_1"]
    if current_state != arrays["ffn_input"]:
        raise ValueError("mixer current-state source differs from ffn_inp callback")
    input_validation = json.loads(args.ffn_input_validation.read_text(encoding="utf-8"))
    if (
        input_validation.get("task") != "P1.413"
        or input_validation.get("capture_sha256")
        != capture_content_sha256(args.ffn_input_capture)
    ):
        raise ValueError("P1.413 FFN input capture identity differs")
    _, input_stages = parse_capture_stages(
        args.ffn_input_capture, "inkling-layer3-ffn-input-join-v1"
    )
    if arrays["ffn_input"] != input_stages["ffn_inp"]["values"].reshape(-1).tolist():
        raise ValueError("mixer current-state input differs from P1.413 ffn_inp")
    for token in range(TOKENS):
        expected_states.extend(rms(prior_state, token * WIDTH))
        expected_states.extend(rms(current_state, token * WIDTH))
    errors["state_rms"] = max_error(expected_states, arrays["mix_states"])
    if errors["state_rms"] > 3e-5:
        raise ValueError(f"mix stack RMSNorm error too high: {errors['state_rms']}")

    query = arrays["mix_queries"]
    for token in range(1, TOKENS):
        if query[token * WIDTH : (token + 1) * WIDTH] != query[:WIDTH]:
            raise ValueError("learned query repeat differs across tokens")

    expected_scores: list[float] = []
    for token in range(TOKENS):
        for state in range(2):
            state_offset = (token * 2 + state) * WIDTH
            q_offset = token * WIDTH
            dot = sum(
                arrays["mix_states"][state_offset + channel] * query[q_offset + channel]
                for channel in range(WIDTH)
            )
            expected_scores.append(dot)
    errors["raw_scores"] = max_error(expected_scores, arrays["mix_scores"])
    if errors["raw_scores"] > 2e-5:
        raise ValueError(f"raw score error too high: {errors['raw_scores']}")

    expected_probs: list[float] = []
    for token in range(TOKENS):
        scaled = [
            value / math.sqrt(WIDTH)
            for value in expected_scores[token * 2 : token * 2 + 2]
        ]
        expected_probs.extend(softmax(scaled))
    errors["softmax"] = max_error(expected_probs, arrays["mix_probabilities"])
    if errors["softmax"] > 2e-6:
        raise ValueError(f"softmax error too high: {errors['softmax']}")

    expected_mix: list[float] = []
    for token in range(TOKENS):
        for channel in range(WIDTH):
            expected_mix.append(
                sum(
                    expected_probs[token * 2 + state]
                    * arrays["mix_states"][(token * 2 + state) * WIDTH + channel]
                    for state in range(2)
                )
            )
    errors["weighted_mix"] = max_error(expected_mix, arrays["mix_reshaped"])
    if errors["weighted_mix"] > 3e-5:
        raise ValueError(f"weighted mix error too high: {errors['weighted_mix']}")
    if arrays["mix_output"] != arrays["mix_reshaped"]:
        raise ValueError("reshape altered mixed output values")
    if arrays["ffn_norm_input"] != arrays["mix_reshaped"]:
        raise ValueError("FFN RMSNorm input differs from reshaped mixer output")

    expected_norm: list[float] = []
    for token in range(TOKENS):
        offset = token * WIDTH
        normalized = rms(arrays["ffn_norm_input"], offset)
        expected_norm.extend(
            value * arrays["ffn_norm_weight"][channel]
            for channel, value in enumerate(normalized)
        )
    errors["ffn_norm_and_weight"] = max_error(
        expected_norm, arrays["ffn_norm_scaled_output"]
    )
    if errors["ffn_norm_and_weight"] > 3e-5:
        raise ValueError(
            f"FFN RMSNorm+weight error too high: {errors['ffn_norm_and_weight']}"
        )
    callbacks = {
        name: {
            "requests": int(metadata[f"{name}_callback_requests"]),
            "observations": int(metadata[f"{name}_callback_observations"]),
        }
        for name in (
            "score",
            "probability",
            "mix",
            "reshape",
            "norm",
            "norm_scaled",
            "state_norm",
        )
    }
    if any(
        counts["requests"] <= 0 or counts["requests"] != counts["observations"]
        for counts in callbacks.values()
    ):
        raise ValueError(
            "requested callback counts do not match evaluated graph callbacks"
        )

    result = {
        "task": "P1.414",
        "result": "PASS layer-3 mixer and FFN normalization against source-ordered references",
        "model_sha256": args.model_sha256,
        "source_revision": SOURCE_REVISION,
        "model_graph_source_sha256": source_hash,
        "capture_sha256": sha256(args.capture),
        "capture_source_sha256": args.capture_source_sha256,
        "capture_binary_sha256": args.capture_binary_sha256,
        "position_ids": list(range(TOKENS)),
        "callback_counts": callbacks,
        "max_absolute_errors": errors,
        "tolerances": {
            "state_rms": 3e-5,
            "raw_scores": 2e-5,
            "softmax": 2e-6,
            "weighted_mix": 3e-5,
            "ffn_norm_and_weight": 3e-5,
        },
        "reshape_and_norm_input_bitwise_equal": True,
        "full_generation_claim": False,
        "gpu_claim": False,
        "performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("PASS P1.414 layer-3 mixer, softmax, weighted mix and FFN norm oracle")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
