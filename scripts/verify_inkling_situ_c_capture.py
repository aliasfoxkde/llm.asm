"""Validate the scalar C SITU operator on pinned Inkling model captures."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from verify_inkling_ffn_gate_up_input_capture import (
    MODEL_SHA256,
    SLOTS,
    SOURCE_REVISION,
    TOKENS,
    parse,
)

P244_SHA256 = "3782a746e1859e10a48256199c18b310dd9eb85ed746cb4172d9409368227c71"
P240_SHA256 = "d1c327d9d741171ec0b7eb55ce894eadbf2a4960b4c80f3a0b31e76f82a4bbd2"
MERGED_WIDTH = 2304
GATE_WIDTH = 1152
BETA = 4.0
LINEAR_BETA = 25.0
ATOL = 2e-6


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_operator(directory: Path) -> ctypes.CDLL:
    root = Path(__file__).resolve().parents[1]
    library = directory / "libinkling_situ.so"
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-fno-tree-vectorize",
            "-mno-avx",
            "-mno-avx2",
            "-mno-fma",
            "-mno-f16c",
            "-shared",
            "-fPIC",
            str(root / "shared/inkling_situ.c"),
            "-lm",
            "-o",
            str(library),
        ],
        check=True,
    )
    operator = ctypes.CDLL(str(library))
    activate = operator.inkling_situ_activate
    activate.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_float),
    ]
    activate.restype = ctypes.c_int
    return operator


def validate(model: Path, gate_up_trace: Path, situ_trace: Path) -> dict[str, object]:
    model_hash = sha256(model)
    if model_hash != MODEL_SHA256:
        raise ValueError("pinned Inkling model SHA-256 mismatch")
    if sha256(gate_up_trace) != P244_SHA256 or sha256(situ_trace) != P240_SHA256:
        raise ValueError("pinned gate/up or SITU trace hash mismatch")
    gate_meta, gate_visits = parse(gate_up_trace, "inkling-ffn-gate-up-input-capture-v1")
    situ_meta, situ_visits = parse(situ_trace, "inkling-ffn-situ-capture-v1")
    for metadata in (gate_meta, situ_meta):
        if (
            metadata.get("source_revision") != SOURCE_REVISION
            or metadata.get("prompt_token_count") != str(TOKENS)
            or metadata.get("state_slots") != ",".join(SLOTS)
        ):
            raise ValueError("source, prompt or state-slot pin differs")
    if set(gate_visits) != set(SLOTS) or set(situ_visits) != set(SLOTS):
        raise ValueError("captured visit set differs")
    if (
        float(situ_meta.get("situ_beta", "nan")) != BETA
        or float(situ_meta.get("situ_linear_beta", "nan")) != LINEAR_BETA
        or situ_meta.get("expert_ffn_width") != str(GATE_WIDTH)
        or situ_meta.get("top_k") != "8"
    ):
        raise ValueError("pinned SITU metadata differs")

    results = []
    with tempfile.TemporaryDirectory(prefix="p1-251-situ-") as temp:
        activate = build_operator(Path(temp)).inkling_situ_activate
        for slot in SLOTS:
            gate_roles = gate_visits[slot]["roles"]
            situ_roles = situ_visits[slot]["roles"]
            merged = gate_roles["gate_up_projection"]["values"]
            prior_merged = situ_roles["merged_gate_up"]["values"]
            actual = situ_roles["situ_output"]["values"]
            if (
                merged.size != TOKENS * 8 * MERGED_WIDTH
                or actual.size != TOKENS * 8 * GATE_WIDTH
                or merged.tobytes() != prior_merged.tobytes()
                or not np.isfinite(merged).all()
                or not np.isfinite(actual).all()
            ):
                raise ValueError(f"model capture shape/bridge differs at slot {slot}")
            output = np.empty(actual.size, dtype=np.float32)
            status = activate(
                merged.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                TOKENS * 8,
                GATE_WIDTH,
                BETA,
                LINEAR_BETA,
                output.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            if status != 0:
                raise ValueError(f"scalar C SITU API rejected captured input at slot {slot}")
            errors = np.abs(output.astype(np.float64) - actual.astype(np.float64))
            maximum = float(np.max(errors))
            if maximum > ATOL:
                raise AssertionError(f"slot {slot}: SITU max error {maximum} > {ATOL}")
            results.append(
                {
                    "state_slot": int(slot),
                    "vectors": TOKENS * 8,
                    "merged_input_elements": int(merged.size),
                    "situ_output_elements": int(actual.size),
                    "input_bridge_to_p240_bitwise": True,
                    "maximum_absolute_error": maximum,
                    "rms_error": float(np.sqrt(np.mean(errors * errors))),
                }
            )
    return {
        "task": "P1.251",
        "model_sha256": model_hash,
        "source_revision": SOURCE_REVISION,
        "p244_gate_up_trace_sha256": P244_SHA256,
        "p240_situ_trace_sha256": P240_SHA256,
        "situ_beta": BETA,
        "situ_linear_beta": LINEAR_BETA,
        "tolerance": ATOL,
        "visits": results,
        "full_runtime_claim": False,
        "performance_claim": False,
        "gpu_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--gate-up-trace", type=Path, required=True)
    parser.add_argument("--situ-trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.model, args.gate_up_trace, args.situ_trace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    maximum = max(item["maximum_absolute_error"] for item in result["visits"])  # type: ignore[attr-defined]
    print(f"PASS scalar C SITU matches pinned captures at slots 11/29/41 (max {maximum:.3g})")


if __name__ == "__main__":
    main()
