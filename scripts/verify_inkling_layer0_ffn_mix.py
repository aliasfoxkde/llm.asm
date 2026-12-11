#!/usr/bin/env python3
"""Validate the positioned layer-0 FFN residual-mix capture."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
MODEL_SOURCE_SHA256 = "bd12e7d43fa1854de1545097524575e100fa5ad9b803c30afe701d7bcb65bce8"
EXPECTED_SHAPES = {
    "mix_scores": (2, 1, 8, 1),
    "mix_states": (2304, 2, 8, 1),
    "mix_queries": (2304, 1, 8, 1),
    "mix_output": (1, 2304, 8, 1),
    "mix_reshaped": (2304, 8, 1, 1),
    "ffn_norm_output": (2304, 1, 8, 1),
}
SOURCE_FRAGMENTS = (
    "ggml_tensor * states = mix_stack({cur});",
    "states = ggml_concat(ctx0, mix_stack(blocks), states, 1);",
    "ggml_tensor * scores = ggml_mul_mat(ctx0, states, queries);",
    "return ggml_mul_mat(ctx0, scores, ggml_cont(ctx0, ggml_transpose(ctx0, states)));",
    "cur = ggml_reshape_2d(ctx0, mix(blocks, cur, layer.ffn_res_query), n_embd, n_tokens);",
    "cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_capture(path: Path) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        lines = source.read().splitlines()
    metadata: dict[str, str] = {}
    stages: dict[str, dict[str, str]] = {}
    index = 0
    while index < len(lines):
        key, _, value = lines[index].partition("\t")
        if key == "stage":
            name = value
            fields: dict[str, str] = {}
            index += 1
            while index < len(lines) and not lines[index].startswith("stage\t"):
                field, separator, content = lines[index].partition("\t")
                if not separator:
                    raise ValueError(f"malformed trace line in stage {name}")
                if field in {"query_weight", "norm_weight"}:
                    metadata[field] = content
                else:
                    fields[field] = content
                index += 1
            stages[name] = fields
            continue
        if key and value:
            metadata[key] = value
        index += 1
    return metadata, stages


def values(stage: dict[str, str], name: str) -> list[float]:
    result = [float.fromhex(item) for item in stage["values_hex"].split(",")]
    if not result or not all(math.isfinite(item) for item in result):
        raise ValueError(f"{name} has missing or non-finite values")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--model-graph-source", type=Path, required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--capture-source-sha256", required=True)
    parser.add_argument("--capture-binary-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.model_sha256 != MODEL_SHA256:
        raise ValueError("model identity differs from pinned Inkling fixture")
    source_digest = sha256(args.model_graph_source)
    if source_digest != MODEL_SOURCE_SHA256:
        raise ValueError("pinned Inkling graph source identity differs")
    source = args.model_graph_source.read_text(encoding="utf-8")
    if any(fragment not in source for fragment in SOURCE_FRAGMENTS):
        raise ValueError("pinned graph source no longer matches the audited mixer path")

    metadata, stages = read_capture(args.capture)
    expected_metadata = {
        "format": "inkling-layer0-ffn-mix-v1",
        "source_revision": SOURCE_REVISION,
        "prompt": "What is 1 + 1?",
        "prompt_token_count": "8",
        "position_ids": "0,1,2,3,4,5,6,7",
        "visit": "0",
        "slot": "0",
        "query_weight": "blk.0.ffn_res_query.weight",
        "norm_weight": "blk.0.ffn_norm.weight",
    }
    if any(metadata.get(key) != value for key, value in expected_metadata.items()):
        raise ValueError(
            "trace prompt, position, initial-state slot or model identity differs"
        )
    if set(stages) != set(EXPECTED_SHAPES):
        raise ValueError("captured stage set differs from the FFN mixer contract")

    parsed: dict[str, list[float]] = {}
    for name, shape in EXPECTED_SHAPES.items():
        stage = stages[name]
        actual_shape = tuple(int(item) for item in stage["shape"].split(","))
        if stage.get("type") != "f32" or actual_shape != shape:
            raise ValueError(
                f"{name} type or shape differs: {stage.get('type')} {actual_shape}"
            )
        parsed[name] = values(stage, name)
        expected_count = math.prod(shape)
        if len(parsed[name]) != expected_count:
            raise ValueError(f"{name} element count differs")

    token_width = 2304
    query = parsed["mix_queries"]
    if any(query[i] != query[i + token_width] for i in range(token_width)):
        raise ValueError("repeated FFN residual query differs across captured tokens")
    if parsed["mix_output"] != parsed["mix_reshaped"]:
        raise ValueError("mix reshape changed the underlying F32 element sequence")

    result = {
        "task": "P1.373",
        "result": "PASS positioned layer-0 FFN mixer capture and reshape boundary",
        "model_sha256": args.model_sha256,
        "source_revision": SOURCE_REVISION,
        "model_graph_source_sha256": source_digest,
        "capture_sha256": sha256(args.capture),
        "capture_source_sha256": args.capture_source_sha256,
        "capture_binary_sha256": args.capture_binary_sha256,
        "position_ids": [0, 1, 2, 3, 4, 5, 6, 7],
        "visit_index": 0,
        "state_slot": 0,
        "stages": {
            name: {
                "shape": list(EXPECTED_SHAPES[name]),
                "elements": len(parsed[name]),
                "finite": True,
                "max_abs": max(abs(value) for value in parsed[name]),
                "node": stages[name]["node"],
            }
            for name in EXPECTED_SHAPES
        },
        "query_repeat_bitwise_equal_across_tokens": True,
        "mix_to_reshape_bitwise_equal": True,
        "numerical_mixer_oracle": False,
        "full_runtime_claim": False,
        "performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("PASS P1.373; positioned mixer, reshape and FFN norm capture validated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
