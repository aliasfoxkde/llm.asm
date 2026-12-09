#!/usr/bin/env python3
"""Validate positioned Inkling layer-4 MoE routing and selected weights."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import struct
import subprocess
from pathlib import Path

import numpy as np

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
MODEL_SOURCE_SHA256 = "bd12e7d43fa1854de1545097524575e100fa5ad9b803c30afe701d7bcb65bce8"
MOE_SOURCE_SHA256 = "8cfa027b1bf853723bd76c82c22d8a253a40a785dda05c002a67d09dc51204c1"
REQUIRED_STAGES = {
    "router_input": ((2304, 8, 1, 1), "f32"),
    "router_logits": ((128, 8, 1, 1), "f32"),
    "router_probabilities": ((128, 8, 1, 1), "f32"),
    "selected_experts": ((8, 8, 1, 1), "i32"),
    "selected_weights": ((1, 8, 8, 1), "f32"),
}
MOE_SOURCE_FRAGMENTS = (
    "probs = ggml_sigmoid(ctx0, logits);",
    "selection_probs = ggml_add(ctx0, probs, exp_probs_b);",
    "selected_experts = ggml_argsort_top_k(ctx0, selection_probs, n_expert_used);",
    "weights = ggml_get_rows(ctx0, probs, selected_experts);",
)
MODEL_SOURCE_FRAGMENTS = (
    "layer.ffn_gate_inp,",
    "layer.ffn_exp_probs_b,",
    "LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID,",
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


def read_capture(path: Path) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        lines = source.read().splitlines()
    metadata: dict[str, str] = {}
    stages: dict[str, dict[str, str]] = {}
    metadata_keys = {
        "router_weight",
        "router_weight_type",
        "router_weight_type_id",
        "router_weight_shape",
        "router_weight_bytes",
        "selection_scores_stage",
        "expert_count",
        "token_count",
        "selected_expert_count",
        "router_input_node",
        "router_logits_node",
        *(
            f"callback_{i}_{kind}"
            for i in range(6)
            for kind in ("requests", "observations")
        ),
    }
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
                if field in metadata_keys:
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


def parse_stage(
    stage: dict[str, str], name: str, dtype: str
) -> list[float] | list[int]:
    shape = tuple(int(value) for value in stage["shape"].split(","))
    expected_shape, expected_type = REQUIRED_STAGES[name]
    if (
        shape != expected_shape
        or stage.get("type") != expected_type
        or dtype != expected_type
    ):
        raise ValueError(f"{name} type/shape mismatch: {stage.get('type')} {shape}")
    value_key = "values_int" if expected_type == "i32" else "values_hex"
    if value_key not in stage:
        raise ValueError(f"{name} missing {value_key}")
    values: list[float] | list[int]
    if expected_type == "i32":
        values = [int(value) for value in stage[value_key].split(",")]
    else:
        values = [float.fromhex(value) for value in stage[value_key].split(",")]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"{name} contains non-finite F32 values")
    count = math.prod(shape)
    if len(values) != count:
        raise ValueError(f"{name} element count mismatch: {len(values)} != {count}")
    return values


def sigmoid(value: float) -> float:
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


def read_stage_values(path: Path, wanted: str) -> list[float]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        active = False
        for line in source:
            key, _, value = line.rstrip("\n").partition("\t")
            if key == "stage":
                if active:
                    break
                active = value == wanted
            elif active and key == "values_hex":
                return [float.fromhex(item) for item in value.split(",")]
    raise ValueError(f"stage {wanted} is absent from the P1.431 mixer capture")


def run_project(runner: list[str], weights: bytes,
                activation: np.ndarray) -> np.ndarray:
    payload = (struct.pack("<IIQ", 128, 2304, len(weights)) + weights +
               np.asarray(activation, dtype="<f4").tobytes())
    completed = subprocess.run(runner, input=payload, capture_output=True,
                               check=True, timeout=60)
    if len(completed.stdout) != 128 * 4:
        raise ValueError("project F32 matvec returned an invalid output length")
    output = np.frombuffer(completed.stdout, dtype="<f4").copy()
    if not np.isfinite(output).all():
        raise ValueError("project F32 matvec returned non-finite logits")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--model-graph-source", type=Path, required=True)
    parser.add_argument("--moe-source", type=Path, required=True)
    parser.add_argument("--ffn-mix-capture", type=Path, required=True)
    parser.add_argument("--ffn-mix-validation", type=Path, required=True)
    parser.add_argument("--router-weight", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--remote-runner")
    parser.add_argument("--remote-runner-sha256")
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--capture-source-sha256", required=True)
    parser.add_argument("--capture-binary-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.model_sha256 != MODEL_SHA256:
        raise ValueError("model identity differs from the pinned Inkling fixture")
    model_source_hash = sha256(args.model_graph_source)
    moe_source_hash = sha256(args.moe_source)
    if model_source_hash != MODEL_SOURCE_SHA256 or moe_source_hash != MOE_SOURCE_SHA256:
        raise ValueError("pinned model or MoE graph source identity differs")
    if len(args.capture_source_sha256) != 64 or len(args.capture_binary_sha256) != 64:
        raise ValueError("capture source and binary hashes are required")
    if bool(args.remote_runner) != bool(args.remote_runner_sha256):
        raise ValueError("remote runner path and SHA-256 must be supplied together")
    remote_command = None
    if args.remote_runner:
        remote_host, separator, remote_path = args.remote_runner.partition(":")
        if not separator or not remote_host or not remote_path.startswith("/"):
            raise ValueError("remote runner must be host:/absolute/path")
        remote_command = ["ssh", remote_host, remote_path]
    model_source = args.model_graph_source.read_text(encoding="utf-8")
    moe_source = args.moe_source.read_text(encoding="utf-8")
    if any(fragment not in model_source for fragment in MODEL_SOURCE_FRAGMENTS):
        raise ValueError(
            "pinned Inkling graph no longer defines the expected router inputs"
        )
    if any(fragment not in moe_source for fragment in MOE_SOURCE_FRAGMENTS):
        raise ValueError(
            "pinned MoE graph no longer defines the audited routing operations"
        )

    metadata, stages = read_capture(args.capture)
    expected_metadata = {
        "format": "inkling-layer4-moe-router-v1",
        "source_revision": SOURCE_REVISION,
        "prompt": "What is 1 + 1?",
        "prompt_token_count": "8",
        "position_ids": "0,1,2,3,4,5,6,7",
        "visit": "0",
        "slot": "0",
        "router_weight": "blk.4.ffn_gate_inp.weight",
        "router_weight_type": "f32",
        "router_weight_type_id": "0",
        "router_weight_shape": "2304,128,1,1",
        "router_weight_bytes": str(2304 * 128 * 4),
        "expert_count": "128",
        "token_count": "8",
        "selected_expert_count": "8",
        "selection_scores_stage": "router_selection_scores",
    }
    if any(metadata.get(key) != value for key, value in expected_metadata.items()):
        raise ValueError(
            "router trace metadata differs from the pinned prompt/model path"
        )
    if metadata.get("router_input_node") != stages.get("router_input", {}).get("node"):
        raise ValueError("router input node metadata differs from captured stage")
    expected_stages = set(REQUIRED_STAGES) | {"router_selection_scores"}
    if set(stages) != expected_stages:
        raise ValueError("router capture stage set differs")
    parsed = {
        name: parse_stage(stage, name, REQUIRED_STAGES[name][1])
        for name, stage in stages.items()
        if name in REQUIRED_STAGES
    }
    selection_scores = parse_stage(
        stages["router_selection_scores"], "router_probabilities", "f32"
    )
    logits = parsed["router_logits"]
    probabilities = parsed["router_probabilities"]
    experts = parsed["selected_experts"]
    weights = parsed["selected_weights"]
    assert isinstance(logits, list) and isinstance(probabilities, list)
    assert isinstance(experts, list) and isinstance(weights, list)
    ffn_norm_output = read_stage_values(args.ffn_mix_capture, "ffn_norm_scaled_output")
    ffn_mix_validation = json.loads(args.ffn_mix_validation.read_text(encoding="utf-8"))
    if (
        ffn_mix_validation.get("task") != "P1.431"
        or ffn_mix_validation.get("capture_sha256")
        != capture_content_sha256(args.ffn_mix_capture)
    ):
        raise ValueError("P1.431 FFN mixer capture identity differs")
    if parsed["router_input"] != ffn_norm_output:
        raise ValueError("layer-4 router input differs from P1.431 FFN norm output")
    weight_payload = args.router_weight.read_bytes()
    if len(weight_payload) != 2304 * 128 * 4:
        raise ValueError("active F32 router weight payload size differs")
    weight_matrix = np.frombuffer(weight_payload, dtype="<f4").reshape(128, 2304)
    activations = np.asarray(parsed["router_input"], dtype=np.float32).reshape(8, 2304)
    captured_logits = np.asarray(logits, dtype=np.float32).reshape(8, 128)
    reference = activations.astype(np.float64) @ weight_matrix.astype(np.float64).T
    project_rows: list[np.ndarray] = []
    remote_rows: list[np.ndarray] = []
    for token in range(8):
        project = run_project([str(args.runner)], weight_payload, activations[token])
        if float(np.max(np.abs(project.astype(np.float64) - captured_logits[token]))) > args.atol:
            raise AssertionError("project F32 router matvec differs from captured logits")
        if float(np.max(np.abs(project.astype(np.float64) - reference[token]))) > args.atol:
            raise AssertionError("project F32 router matvec differs from F64 reference")
        project_rows.append(project)
        if remote_command:
            remote = run_project(remote_command, weight_payload, activations[token])
            if not np.array_equal(remote, project):
                raise AssertionError("T5500 and local F32 router outputs differ")
            remote_rows.append(remote)
    for i in range(6):
        requests = int(metadata[f"callback_{i}_requests"])
        observations = int(metadata[f"callback_{i}_observations"])
        if requests <= 0 or requests != observations:
            raise ValueError(f"callback {i} request and observation counts differ")
    sigmoid_error = max(
        abs(probabilities[i] - sigmoid(logits[i])) for i in range(len(logits))
    )
    if sigmoid_error > 1e-6:
        raise ValueError(
            f"sigmoid probability maximum error too large: {sigmoid_error}"
        )

    expert_count = 128
    token_count = 8
    selected_count = 8
    for token in range(token_count):
        score_row = selection_scores[token * expert_count : (token + 1) * expert_count]
        ids = experts[token * selected_count : (token + 1) * selected_count]
        if len(set(ids)) != selected_count or any(
            index < 0 or index >= expert_count for index in ids
        ):
            raise ValueError(
                f"selected expert IDs invalid or duplicated for token {token}"
            )
        expected = sorted(
            range(expert_count), key=lambda index: score_row[index], reverse=True
        )[:selected_count]
        if ids != expected:
            raise ValueError(
                f"top-k IDs differ from the captured selection scores for token {token}"
            )
        actual_weights = weights[token * selected_count : (token + 1) * selected_count]
        expected_weights = [
            probabilities[token * expert_count + index] for index in ids
        ]
        if actual_weights != expected_weights:
            raise ValueError(
                f"selected weights do not gather unbiased sigmoid probabilities for token {token}"
            )

    result = {
        "task": "P1.432",
        "result": "PASS positioned layer-4 MoE logits, sigmoid, top-k and selected weights",
        "model_sha256": args.model_sha256,
        "source_revision": SOURCE_REVISION,
        "model_graph_source_sha256": model_source_hash,
        "moe_graph_source_sha256": moe_source_hash,
        "capture_sha256": capture_content_sha256(args.capture),
        "capture_source_sha256": args.capture_source_sha256,
        "capture_binary_sha256": args.capture_binary_sha256,
        "router_weight_sha256": hashlib.sha256(weight_payload).hexdigest(),
        "ffn_mix_capture_sha256": capture_content_sha256(args.ffn_mix_capture),
        "position_ids": [0, 1, 2, 3, 4, 5, 6, 7],
        "visit_index": 0,
        "state_slot": 0,
        "expert_count": expert_count,
        "selected_experts_per_token": selected_count,
        "token_count": token_count,
        "sigmoid_max_absolute_error": sigmoid_error,
        "router_input_matches_p1_431_ffn_norm_output_bitwise": True,
        "project_f32_matvec_capture_max_absolute_error": float(np.max(np.abs(
            np.stack(project_rows).astype(np.float64) - captured_logits))),
        "project_f32_matvec_reference_max_absolute_error": float(np.max(np.abs(
            np.stack(project_rows).astype(np.float64) - reference))),
        "project_f32_matvec_output_count": 8 * 128,
        "local_t5500_project_max_absolute_error": (
            float(np.max(np.abs(np.stack(remote_rows).astype(np.float64) -
                                np.stack(project_rows)))) if remote_rows else None
        ),
        "remote_runner_sha256": args.remote_runner_sha256,
        "callback_counts_match": True,
        "topk_matches_captured_selection_scores": True,
        "selected_weights_match_unbiased_probability_gather_bitwise": True,
        "expert_matmuls_captured": False,
        "full_runtime_claim": False,
        "performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("PASS P1.432; router sigmoid, top-k IDs and selected weights validated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
