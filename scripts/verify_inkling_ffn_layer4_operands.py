#!/usr/bin/env python3
"""Reconstruct captured Inkling layer-4 state from source-ordered operands."""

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
ORACLE_SHA256 = "58581906cc96fdee90ab163397b18e06c5391f849001002d17f8ab95f84443f9"
SLOTS = ("29", "41")
ELEMENTS = 2304 * 8
EXPECTED_ROLES = {
    "prior_l_out": ("l_out-3", "ADD"),
    "attention_output": ("attn_out-4", "SCALE"),
    "ffn_output": ("ffn_out-4", "SCALE"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_operator(root: Path, temporary: Path):
    library_path = temporary / "libinkling_residual_add.so"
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
    pointer = ctypes.POINTER(ctypes.c_float)
    library.inkling_residual_add_f32.argtypes = [
        pointer,
        pointer,
        ctypes.c_uint64,
        pointer,
    ]
    library.inkling_residual_add_f32.restype = ctypes.c_int
    return library.inkling_residual_add_f32


def values(record: dict, role: str, node: str, operation: str) -> np.ndarray:
    if (
        record.get("node_name") != node
        or record.get("op") != operation
        or record.get("type") != "f32"
        or record.get("shape") != "2304,8,1,1"
    ):
        raise ValueError(f"layer-4 operand metadata differs: {role}")
    result = np.fromiter(
        (float.fromhex(value) for value in str(record["values_hex"]).split(",")),
        dtype=np.float32,
        count=ELEMENTS,
    )
    if result.size != ELEMENTS or not np.isfinite(result).all():
        raise ValueError(f"layer-4 operand values invalid: {role}")
    return result


def add(function, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    output = np.empty_like(left)
    pointer = ctypes.POINTER(ctypes.c_float)
    status = function(
        left.ctypes.data_as(pointer),
        right.ctypes.data_as(pointer),
        ELEMENTS,
        output.ctypes.data_as(pointer),
    )
    if status:
        raise ValueError(f"baseline residual add rejected layer-4 input: {status}")
    return output


def validate(root: Path, model: Path, trace: Path, oracle: Path) -> dict:
    if sha256(model) != MODEL_SHA256:
        raise ValueError("pinned Inkling model hash mismatch")
    if sha256(oracle) != ORACLE_SHA256:
        raise ValueError("P1.314 layer-5 operand oracle hash mismatch")
    metadata, visits = parse(trace)
    oracle_meta, oracle_visits = parse(oracle)
    if (
        metadata.get("format") != "inkling-ffn-layer4-raw-operands-v1"
        or metadata.get("source_revision") != SOURCE_REVISION
        or metadata.get("prompt_token_count") != "8"
        or metadata.get("state_slots") != ",".join(SLOTS)
        or oracle_meta.get("format") != "inkling-ffn-layer5-raw-operands-v1"
        or oracle_meta.get("source_revision") != SOURCE_REVISION
        or set(visits) != set(SLOTS)
        or set(oracle_visits) != set(SLOTS)
    ):
        raise ValueError("layer-4 capture/oracle identity differs")

    root = root.resolve()
    with tempfile.TemporaryDirectory(prefix="p1-317-layer4-add-") as directory:
        function = load_operator(root, Path(directory))
        results = {}
        for slot in SLOTS:
            roles = visits[slot]
            if set(roles) != set(EXPECTED_ROLES) | {"layer4_output_contract"}:
                raise ValueError(f"layer-4 role set differs at slot {slot}")
            contract = roles["layer4_output_contract"]
            if (
                contract.get("node_name") != "l_out-4"
                or contract.get("op") != "ADD"
                or contract.get("type") != "f32"
                or contract.get("shape") != "2304,8,1,1"
                or contract.get("source0_name") != "ffn_inp-4"
                or contract.get("source1_name") != "ffn_out-4"
                or contract.get("ffn_input_source0_name") != "l_out-3"
                or contract.get("ffn_input_source1_name") != "attn_out-4"
            ):
                raise ValueError(f"layer-4 output ancestry differs at slot {slot}")
            arrays = {
                role: values(roles[role], role, node, operation)
                for role, (node, operation) in EXPECTED_ROLES.items()
            }
            expected = values(
                oracle_visits[slot]["prior_l_out"],
                "l_out-4 oracle",
                "l_out-4",
                "ADD",
            )
            actual = add(
                function,
                add(function, arrays["prior_l_out"], arrays["attention_output"]),
                arrays["ffn_output"],
            )
            if actual.tobytes() != expected.tobytes():
                differing = int(np.count_nonzero(actual != expected))
                raise AssertionError(
                    f"layer-4 reconstruction differs at slot {slot}: {differing} values"
                )
            results[slot] = {
                "elements": ELEMENTS,
                "operand_nodes": ["l_out-3", "attn_out-4", "ffn_out-4"],
                "output_node": "l_out-4",
                "sequential_f32_adds": 2,
                "bitwise_equal": True,
            }

    return {
        "task": "P1.317",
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
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(Path(__file__).resolve().parents[1], args.model, args.trace, args.oracle)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS P1.317 layer-4 F32 residual reconstruction")


if __name__ == "__main__":
    main()
