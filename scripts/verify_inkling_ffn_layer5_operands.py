#!/usr/bin/env python3
"""Reconstruct the captured layer-5 block output from source-ordered operands."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from verify_inkling_control_projection_capture import parse

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
ORACLE_SHA256 = "764f959b72e0fb784019a5c5d9b9ebaf2bd376aba7001158c35d8c3cd42e0548"
SLOTS = ("29", "41")
ELEMENTS = 2304 * 8
EXPECTED_ROLES = {
    "prior_l_out": ("l_out-4", "ADD"),
    "attention_output": ("attn_out-5", "SCALE"),
    "ffn_output": ("ffn_out-5", "SCALE"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_operator(root: Path, directory: Path) -> ctypes.CDLL:
    library_path = directory / "libinkling_residual_add.so"
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-ffp-contract=off",
            "-fno-tree-vectorize",
            "-march=x86-64",
            "-mno-avx",
            "-mno-avx2",
            "-mno-fma",
            "-mno-f16c",
            "-fPIC",
            "-shared",
            str(root / "shared/inkling_residual_add.c"),
            "-lm",
            "-o",
            str(library_path),
        ],
        check=True,
    )
    subprocess.run(
        [
            "python3",
            str(root / "scripts/audit_isa.py"),
            "--no-avx",
            str(library_path),
        ],
        check=True,
    )
    library = ctypes.CDLL(str(library_path))
    library.inkling_residual_add_f32.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
    ]
    library.inkling_residual_add_f32.restype = ctypes.c_int
    return library


def read_values(record: dict, role: str, expected_node: str) -> np.ndarray:
    if (
        record.get("node_name") != expected_node
        or record.get("type") != "f32"
        or record.get("shape") != "2304,8,1,1"
    ):
        raise ValueError(f"layer-5 role metadata differs: {role}")
    values = np.fromiter(
        (float.fromhex(value) for value in str(record["values_hex"]).split(",")),
        dtype=np.float32,
        count=ELEMENTS,
    )
    if values.size != ELEMENTS or not np.isfinite(values).all():
        raise ValueError(f"layer-5 value count/finiteness differs: {role}")
    return values


def reconstruct(
    function, prior: np.ndarray, attention: np.ndarray, ffn_output: np.ndarray
) -> np.ndarray:
    first_sum = np.empty_like(prior)
    result = np.empty_like(prior)
    pointer = ctypes.POINTER(ctypes.c_float)
    status = function(
        prior.ctypes.data_as(pointer),
        attention.ctypes.data_as(pointer),
        ELEMENTS,
        first_sum.ctypes.data_as(pointer),
    )
    if status:
        raise ValueError(f"first layer-5 residual add failed: status {status}")
    status = function(
        first_sum.ctypes.data_as(pointer),
        ffn_output.ctypes.data_as(pointer),
        ELEMENTS,
        result.ctypes.data_as(pointer),
    )
    if status:
        raise ValueError(f"second layer-5 residual add failed: status {status}")
    return result


def validate(root: Path, model: Path, trace: Path, oracle_path: Path) -> dict:
    if sha256(model) != MODEL_SHA256:
        raise ValueError("pinned Inkling model hash mismatch")
    if sha256(oracle_path) != ORACLE_SHA256:
        raise ValueError("P1.293 raw state oracle hash mismatch")
    metadata, visits = parse(trace)
    oracle_meta, oracle_visits = parse(oracle_path)
    if (
        metadata.get("format") != "inkling-ffn-layer5-raw-operands-v1"
        or metadata.get("source_revision") != SOURCE_REVISION
        or metadata.get("prompt_token_count") != "8"
        or metadata.get("state_slots") != ",".join(SLOTS)
        or oracle_meta.get("source_revision") != SOURCE_REVISION
        or set(visits) != set(SLOTS)
        or set(oracle_visits) != set(SLOTS)
    ):
        raise ValueError("layer-5 capture/oracle identity differs")

    root = root.resolve()
    with tempfile.TemporaryDirectory(prefix="p1-314-layer5-add-") as temporary:
        library = build_operator(root, Path(temporary))
        function = library.inkling_residual_add_f32
        results = {}
        for slot in SLOTS:
            roles = visits[slot]
            if set(roles) != set(EXPECTED_ROLES) | {"layer5_output_contract"}:
                raise ValueError(f"layer-5 role set differs at slot {slot}")
            output_contract = roles["layer5_output_contract"]
            if (
                output_contract.get("node_name") != "l_out-5"
                or output_contract.get("op") != "ADD"
                or output_contract.get("shape") != "2304,8,1,1"
                or output_contract.get("source0_name") != "ffn_inp-5"
                or output_contract.get("source1_name") != "ffn_out-5"
                or output_contract.get("ffn_input_source0_name") != "l_out-4"
                or output_contract.get("ffn_input_source1_name") != "attn_out-5"
            ):
                raise ValueError(f"layer-5 output ancestry differs at slot {slot}")
            arrays = {}
            for role, (node, operation) in EXPECTED_ROLES.items():
                record = roles[role]
                if record.get("op") != operation:
                    raise ValueError(f"layer-5 operation differs at slot {slot}: {role}")
                arrays[role] = read_values(record, role, node)
            expected_record = oracle_visits[slot]["block_last_raw_state"]
            expected = read_values(expected_record, "block_last_raw_state", "l_out-5")
            if expected_record.get("op") != "ADD":
                raise ValueError(f"layer-5 output oracle is not an ADD at slot {slot}")
            actual = reconstruct(
                function,
                arrays["prior_l_out"],
                arrays["attention_output"],
                arrays["ffn_output"],
            )
            if actual.tobytes() != expected.tobytes():
                differing = int(np.count_nonzero(actual != expected))
                raise AssertionError(
                    f"layer-5 residual reconstruction differs at slot {slot}: {differing} values"
                )
            results[slot] = {
                "elements": ELEMENTS,
                "operand_nodes": ["l_out-4", "attn_out-5", "ffn_out-5"],
                "output_node": "l_out-5",
                "sequential_f32_adds": 2,
                "bitwise_equal": True,
            }

    return {
        "task": "P1.314",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "capture_sha256": sha256(trace),
        "oracle_sha256": ORACLE_SHA256,
        "residual_operator_sha256": sha256(root / "shared/inkling_residual_add.c"),
        "visits": results,
        "full_runtime_claim": False,
        "gpu_or_performance_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument(
        "--oracle",
        type=Path,
        default=Path("docs/history/evidence/2026-12-06-p1-293-main-ffn-mix-raw.tsv.gz"),
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(Path(__file__).resolve().parents[1], args.model, args.trace, args.oracle)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS P1.314 layer-5 F32 residual reconstruction")


if __name__ == "__main__":
    main()
