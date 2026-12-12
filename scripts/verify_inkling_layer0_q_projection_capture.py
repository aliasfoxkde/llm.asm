#!/usr/bin/env python3
"""Verify the pinned Inkling token-input to layer-0 Q projection capture."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from verify_inkling_control_projection_capture import parse, sha256

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
TOKEN_FIXTURE_SHA256 = "383c10da306a247c7de2cce6a7bd9626e0ccf8c6943ca8cd2689285550582234"
INVENTORY_SHA256 = "30a32f0c1dba89ec8def19c18de167cfaf08bc16a8a7e18b19460750b74ade39"
RAW_TRACE_SHA256 = "764f959b72e0fb784019a5c5d9b9ebaf2bd376aba7001158c35d8c3cd42e0548"


def read_values(record: dict[str, object]) -> np.ndarray:
    values = record.get("values_hex")
    shape = tuple(int(x) for x in str(record["shape"]).split(","))
    if not isinstance(values, str):
        raise TypeError("capture is missing hexadecimal values")
    parsed = np.fromiter(
        (float.fromhex(value) for value in values.split(",")),
        dtype=np.float32,
    )
    if parsed.size != int(np.prod(shape)):
        raise ValueError("capture shape and value count differ")
    return parsed.reshape(tuple(reversed(shape)))


def verify(
    model: Path | None,
    capture_path: Path,
    upstream: Path,
    evidence: Path,
    remote_model_sha256: str | None,
) -> dict:
    if model is not None and sha256(model) != MODEL_SHA256:
        raise ValueError("pinned IQ3_S model SHA-256 mismatch")
    if model is None and remote_model_sha256 != MODEL_SHA256:
        raise ValueError("remote model SHA-256 proof is missing or differs")
    source_revision = subprocess.run(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if source_revision != SOURCE_REVISION:
        raise ValueError(f"pinned source revision mismatch: {source_revision}")
    source_file = upstream / "src/models/inkling2.cpp"
    source = source_file.read_text()
    if "ggml_tensor * Qcur = build_lora_mm(layer.wq, inputs[0]);" not in source:
        raise ValueError("pinned Q projection source expression is missing")

    artifact_hashes_path = evidence / "2026-12-07-p1-332-artifact-hashes.json"
    artifact_hashes = json.loads(artifact_hashes_path.read_text())
    capture_program = (
        Path(__file__).resolve().parent / "reference/inkling_layer0_q_projection_capture.cpp"
    )
    if (
        artifact_hashes.get("model_sha256") != MODEL_SHA256
        or artifact_hashes.get("source_revision") != SOURCE_REVISION
        or artifact_hashes.get("source_file_sha256") != sha256(source_file)
        or artifact_hashes.get("capture_program_sha256") != sha256(capture_program)
        or artifact_hashes.get("compressed_capture_sha256") != sha256(capture_path)
    ):
        raise ValueError("remote capture host artifact hash manifest differs")

    token_fixture = evidence / "2026-12-05-p1-124-tokenizer-fixture-validation.json"
    inventory_path = evidence / "2026-12-04-t5500-inkling-iq3s-runtime-tensors.json"
    p1311_path = evidence / "2026-12-06-p1-311-validation.json"
    raw_trace = evidence / "2026-12-06-p1-293-main-ffn-mix-raw.tsv.gz"
    for path, expected in (
        (token_fixture, TOKEN_FIXTURE_SHA256),
        (inventory_path, INVENTORY_SHA256),
        (raw_trace, RAW_TRACE_SHA256),
    ):
        if sha256(path) != expected:
            raise ValueError(f"pinned evidence hash differs: {path.name}")
    if json.loads(token_fixture.read_text()).get("token_ids") != [
        1775,
        149884,
        220,
        16,
        196986,
        220,
        16,
        30,
    ]:
        raise ValueError("pinned eight-token fixture differs")
    p1311 = json.loads(p1311_path.read_text())
    if (
        p1311.get("model_sha256") != MODEL_SHA256
        or p1311.get("raw_trace_sha256") != RAW_TRACE_SHA256
        or p1311.get("matches_initial_block_state_slots_29_41_bitwise") is not True
    ):
        raise ValueError("P1.311 computed embedding acceptance evidence is absent")

    metadata, visits = parse(capture_path)
    if metadata != {
        "format": "inkling-layer0-q-projection-v1",
        "source_revision": SOURCE_REVISION,
        "prompt": "What is 1 + 1?",
        "prompt_token_count": "8",
        "qcur_callback": "Qcur-0",
    } or set(visits) != {"0"}:
        raise ValueError("capture format, source, prompt, or visit identity differs")
    visit = visits["0"]
    expected_roles = {
        "layer_input": ("F32", (2304, 8, 1, 1)),
        "attention_rms_output": ("F32", (2304, 8, 1, 1)),
        "q_projection_input": ("F32", (2304, 8, 1, 1)),
        "q_projection_output": ("F32", (3072, 8, 1, 1)),
    }
    if set(visit) != set(expected_roles):
        raise ValueError("captured role set differs")
    for role, (type_name, shape) in expected_roles.items():
        record = visit[role]
        if (
            record.get("type") != type_name.lower()
            or tuple(int(x) for x in str(record["shape"]).split(",")) != shape
        ):
            raise ValueError(f"{role} descriptor differs")
    if (
        visit["layer_input"].get("op") != "MUL"
        or visit["layer_input"].get("source1_name") != "token_embd_norm.weight"
    ):
        raise ValueError("layer input is not the token embedding normalization output")
    if visit["attention_rms_output"].get("op") != "RMS_NORM" or visit["attention_rms_output"].get(
        "source0_name"
    ) != visit["layer_input"].get("node_name"):
        raise ValueError("attention input normalization operator differs")
    if (
        visit["q_projection_input"].get("source0_name")
        != visit["attention_rms_output"].get("node_name")
        or visit["q_projection_input"].get("source1_name") != "blk.0.attn_norm.weight"
    ):
        raise ValueError("Q projection activation is not the learned attention-normalized input")
    if visit["q_projection_output"].get("op") != "MUL_MAT":
        raise ValueError("selected Q projection output is not MUL_MAT")
    if visit["q_projection_output"].get("source0_name") != "blk.0.attn_q.weight":
        raise ValueError("selected Q projection weight differs")
    if visit["q_projection_input"].get("node_name") != visit["q_projection_output"].get(
        "source1_name"
    ):
        raise ValueError("selected Q projection input is not its captured activation source")

    _, raw_visits = parse(raw_trace)
    embedded = read_values(visit["layer_input"])
    expected_29 = np.fromiter(
        (
            float.fromhex(value)
            for value in raw_visits["29"]["block_previous_raw_state"]["values_hex"].split(",")
        ),
        dtype=np.float32,
    ).reshape(1, 1, 8, 2304)
    expected_41 = np.fromiter(
        (
            float.fromhex(value)
            for value in raw_visits["41"]["block_previous_raw_state"]["values_hex"].split(",")
        ),
        dtype=np.float32,
    ).reshape(1, 1, 8, 2304)
    if (
        embedded.shape != expected_29.shape
        or not np.array_equal(embedded, expected_29)
        or not np.array_equal(embedded, expected_41)
    ):
        raise AssertionError("captured layer-0 input differs from computed P1.311 token state")

    inventory = json.loads(inventory_path.read_text())
    q_weight = next(item for item in inventory["tensors"] if item["name"] == "blk.0.attn_q.weight")
    if q_weight.get("shape") != [2304, 3072] or q_weight.get("type_name") != "Q4_K":
        raise ValueError("pinned Q weight tensor inventory differs")
    return {
        "task": "P1.332",
        "source_revision": source_revision,
        "source_file_sha256": sha256(source_file),
        "model_sha256": MODEL_SHA256,
        "model_hash_verified_on_capture_host": model is None,
        "capture_sha256": sha256(capture_path),
        "capture_binary_sha256": artifact_hashes["capture_binary_sha256"],
        "libllama_sha256": artifact_hashes["libllama_sha256"],
        "libggml_cpu_sha256": artifact_hashes["libggml_cpu_sha256"],
        "token_fixture_sha256": TOKEN_FIXTURE_SHA256,
        "inventory_sha256": INVENTORY_SHA256,
        "token_ids": [1775, 149884, 220, 16, 196986, 220, 16, 30],
        "layer_input_shape": [2304, 8, 1, 1],
        "matches_computed_token_state_and_slots_29_41_bitwise": True,
        "attention_rms_output_shape": [2304, 8, 1, 1],
        "q_projection": {
            "source_expression": "build_lora_mm(layer.wq, inputs[0])",
            "weight": "blk.0.attn_q.weight",
            "weight_type": "Q4_K",
            "weight_shape": [2304, 3072],
            "input_shape": [2304, 8, 1, 1],
            "output_shape": [3072, 8, 1, 1],
        },
        "full_runtime_claim": False,
        "gpu_or_performance_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    model_group = parser.add_mutually_exclusive_group(required=True)
    model_group.add_argument("--model", type=Path)
    model_group.add_argument(
        "--model-sha256", help="SHA-256 independently computed on the capture host"
    )
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, default=Path("build/p1-165-upstream"))
    parser.add_argument("--evidence", type=Path, default=Path("docs/history/evidence"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.model, args.capture, args.upstream, args.evidence, args.model_sha256)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS P1.332 bitwise token-to-layer0 input and Q projection capture")


if __name__ == "__main__":
    main()
