#!/usr/bin/env python3
"""Recompute P1.293 current raw FFN states from P1.218 residual operands."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from verify_inkling_control_projection_capture import parse as parse_raw
from verify_inkling_ffn_residual import parse as parse_residual

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
RAW_TRACE_SHA256 = "764f959b72e0fb784019a5c5d9b9ebaf2bd376aba7001158c35d8c3cd42e0548"
RESIDUAL_TRACE_SHA256 = "6d0a02a4f7545f61ede92dbf8dc3ea968d5453ff776ca1c2a14aa8eec2ebfbd9"
SLOTS = (29, 41)
ELEMENTS = 2304 * 8


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_operator(root: Path, directory: Path) -> ctypes.CDLL:
    library = directory / "libinkling_residual_add.so"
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
            str(library),
        ],
        check=True,
    )
    subprocess.run(
        [
            "python3",
            str(root / "scripts/audit_isa.py"),
            "--no-avx",
            str(library),
        ],
        check=True,
    )
    result = ctypes.CDLL(str(library))
    function = result.inkling_residual_add_f32
    pointer = ctypes.POINTER(ctypes.c_float)
    function.argtypes = [pointer, pointer, ctypes.c_uint64, pointer]
    function.restype = ctypes.c_int
    return result


def validate(root: Path, evidence: Path) -> dict:
    raw_path = evidence / "2026-12-06-p1-293-main-ffn-mix-raw.tsv.gz"
    residual_path = evidence / "2026-12-05-p1-218-residual.tsv.gz"
    if sha256(raw_path) != RAW_TRACE_SHA256 or sha256(residual_path) != RESIDUAL_TRACE_SHA256:
        raise ValueError("P1.218/P1.293 pinned trace hash mismatch")
    raw_meta, raw_visits = parse_raw(raw_path)
    residual_meta, residual_visits = parse_residual(residual_path)
    if (
        raw_meta.get("source_revision") != SOURCE_REVISION
        or raw_meta.get("state_slots") != "29,41"
        or residual_meta.get("source_revision") != SOURCE_REVISION
        or residual_meta.get("prompt_token_count") != "8"
        or residual_meta.get("attn_res_block_size") != "6"
    ):
        raise ValueError("P1.218/P1.293 trace metadata differs")
    residual_by_slot = {int(item["slot"]): item for item in residual_visits}
    with tempfile.TemporaryDirectory(prefix="p1-308-residual-add-") as temporary:
        library = build_operator(root, Path(temporary))
        function = library.inkling_residual_add_f32
        pointer = ctypes.POINTER(ctypes.c_float)
        results = []
        for slot in SLOTS:
            visit = residual_by_slot[slot]["roles"]
            prior = np.ascontiguousarray(visit["prior_l_out"]["values"], dtype=np.float32).reshape(
                -1
            )
            attention = np.ascontiguousarray(visit["attn_out"]["values"], dtype=np.float32).reshape(
                -1
            )
            current_record = raw_visits[str(slot)]["current_raw_state"]
            expected = np.fromiter(
                (float.fromhex(value) for value in current_record["values_hex"].split(",")),
                dtype=np.float32,
                count=ELEMENTS,
            )
            if prior.size != ELEMENTS or attention.size != ELEMENTS or expected.size != ELEMENTS:
                raise ValueError(f"residual width differs at state slot {slot}")
            actual = np.empty_like(expected)
            status = function(
                prior.ctypes.data_as(pointer),
                attention.ctypes.data_as(pointer),
                ELEMENTS,
                actual.ctypes.data_as(pointer),
            )
            if status:
                raise ValueError(f"C residual operator rejected state slot {slot}: {status}")
            if actual.tobytes() != expected.tobytes():
                raise AssertionError(
                    f"computed ffn_inp differs from P1.293 raw state at slot {slot}"
                )
            results.append(
                {
                    "state_slot": slot,
                    "elements": ELEMENTS,
                    "prior_l_out_node": visit["prior_l_out"]["node"],
                    "attention_node": visit["attn_out"]["node"],
                    "expected_current_node": current_record["node_name"],
                    "bitwise_equal": True,
                }
            )
        return {
            "task": "P1.308",
            "model_sha256": MODEL_SHA256,
            "source_revision": SOURCE_REVISION,
            "p1_218_trace_sha256": RESIDUAL_TRACE_SHA256,
            "p1_293_trace_sha256": RAW_TRACE_SHA256,
            "operator_source_sha256": sha256(root / "shared/inkling_residual_add.c"),
            "computed_state_role": "current_raw_state",
            "visits": results,
            "full_runtime_claim": False,
            "gpu_or_performance_claim": False,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path("docs/history/evidence"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    result = validate(root, args.evidence)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS computed P1.218 residual additions equal P1.293 raw FFN current states bitwise")


if __name__ == "__main__":
    main()
