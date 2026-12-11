"""Validate composed IQ3_XXS indexed projection and C SITU on Inkling captures."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from ggml_q8_k import quantize_q8_k
from gguf_q2_to_asmbin import GGML_IQ3_XXS, GGUF
from verify_inkling_ffn_gate_up_input_capture import (
    MODEL_SHA256,
    SLOTS,
    SOURCE_REVISION,
    TOKENS,
    parse,
)

P244_SHA256 = "3782a746e1859e10a48256199c18b310dd9eb85ed746cb4172d9409368227c71"
P240_SHA256 = "d1c327d9d741171ec0b7eb55ce894eadbf2a4960b4c80f3a0b31e76f82a4bbd2"
INPUT_WIDTH = 2304
GATE_WIDTH = 1152
EXPERTS = 128
TOP_K = 8
BETA = 4.0
LINEAR_BETA = 25.0
PROJECTION_ATOL = 1e-5
SITU_ATOL = 2e-6


class IndexedTensor(ctypes.Structure):
    _fields_ = [
        ("ggml_type_id", ctypes.c_uint32),
        ("rank", ctypes.c_uint32),
        ("dimensions", ctypes.c_uint64 * 3),
        ("tensor_byte_size", ctypes.c_uint64),
        ("payload_byte_size", ctypes.c_uint64),
        ("weight_payload", ctypes.c_void_p),
    ]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_operators(directory: Path) -> tuple[ctypes.CDLL, ctypes.CDLL]:
    root = Path(__file__).resolve().parents[1]
    flags = [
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
    ]
    projection_path = directory / "libiq3_xxs.so"
    situ_path = directory / "libsitu.so"
    subprocess.run(
        flags
        + [
            str(root / "shared/inkling_iq3_xxs_q8_k_runtime.c"),
            "-o",
            str(projection_path),
        ],
        check=True,
    )
    subprocess.run(
        flags
        + [
            str(root / "shared/inkling_situ.c"),
            "-lm",
            "-o",
            str(situ_path),
        ],
        check=True,
    )
    projection = ctypes.CDLL(str(projection_path))
    indexed = projection.inkling_iq3_xxs_project_indexed
    indexed.argtypes = [
        ctypes.POINTER(IndexedTensor),
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint64,
    ]
    indexed.restype = ctypes.c_int
    situ = ctypes.CDLL(str(situ_path))
    activate = situ.inkling_situ_activate
    activate.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_float),
    ]
    activate.restype = ctypes.c_int
    return projection, situ


def validate(model: Path, gate_up_trace: Path, situ_trace: Path) -> dict[str, object]:
    model_hash = sha256(model)
    if model_hash != MODEL_SHA256:
        raise ValueError("pinned Inkling model SHA-256 mismatch")
    if sha256(gate_up_trace) != P244_SHA256 or sha256(situ_trace) != P240_SHA256:
        raise ValueError("pinned P1.244/P1.240 capture hash mismatch")
    gate_meta, gate_visits = parse(
        gate_up_trace, "inkling-ffn-gate-up-input-capture-v1"
    )
    situ_meta, situ_visits = parse(situ_trace, "inkling-ffn-situ-capture-v1")
    for metadata in (gate_meta, situ_meta):
        if (
            metadata.get("source_revision") != SOURCE_REVISION
            or metadata.get("prompt_token_count") != str(TOKENS)
            or metadata.get("state_slots") != ",".join(SLOTS)
        ):
            raise ValueError("pinned source/prompt/visit contract mismatch")
    if set(gate_visits) != set(SLOTS) or set(situ_visits) != set(SLOTS):
        raise ValueError("captured state-slot set differs")
    if (
        float(situ_meta.get("situ_beta", "nan")) != BETA
        or float(situ_meta.get("situ_linear_beta", "nan")) != LINEAR_BETA
    ):
        raise ValueError("pinned SITU beta metadata differs")

    gguf = GGUF(str(model))
    try:
        tensor = gguf.tensors.get("blk.11.ffn_gate_up_exps.weight")
        tensor_bytes = EXPERTS * INPUT_WIDTH * INPUT_WIDTH // 256 * 98
        if (
            tensor is None
            or tensor["type"] != GGML_IQ3_XXS
            or tensor["shape"] != (EXPERTS, INPUT_WIDTH, INPUT_WIDTH)
            or tensor["nbytes"] != tensor_bytes
        ):
            raise ValueError("pinned IQ3_XXS tensor metadata differs")
        gguf.f.seek(tensor["start"])
        full_payload = gguf.f.read(tensor_bytes)
        if len(full_payload) != tensor_bytes:
            raise ValueError("truncated IQ3_XXS tensor payload")

        per_slot = []
        projection_squared_error = 0.0
        situ_squared_error = 0.0
        projection_count = 0
        situ_count = 0
        global_projection_max = 0.0
        global_situ_max = 0.0
        with tempfile.TemporaryDirectory(prefix="p1-252-iq3-situ-") as temp:
            projection_lib, situ_lib = build_operators(Path(temp))
            tensor_buffer = ctypes.create_string_buffer(full_payload)
            tensor_view = IndexedTensor(
                GGML_IQ3_XXS,
                3,
                (ctypes.c_uint64 * 3)(INPUT_WIDTH, INPUT_WIDTH, EXPERTS),
                tensor_bytes,
                tensor_bytes,
                ctypes.cast(tensor_buffer, ctypes.c_void_p),
            )
            for slot in SLOTS:
                input_roles = gate_visits[slot]["roles"]
                situ_roles = situ_visits[slot]["roles"]
                activations = input_roles["gate_up_activation_input"]["values"].reshape(
                    TOKENS, INPUT_WIDTH
                )
                ids = np.ascontiguousarray(
                    input_roles["selected_experts"]["values"].reshape(TOKENS, TOP_K),
                    dtype=np.int32,
                )
                upstream_projection = input_roles["gate_up_projection"]["values"]
                p240_projection = situ_roles["merged_gate_up"]["values"]
                upstream_situ = situ_roles["situ_output"]["values"]
                if (
                    upstream_projection.size != TOKENS * TOP_K * INPUT_WIDTH
                    or upstream_situ.size != TOKENS * TOP_K * GATE_WIDTH
                    or upstream_projection.tobytes() != p240_projection.tobytes()
                ):
                    raise ValueError(f"P1.244/P1.240 projection bridge differs at slot {slot}")
                packed_activations = b"".join(
                    quantize_q8_k(token) for token in activations
                )
                projection = np.empty(upstream_projection.size, dtype=np.float32)
                status = projection_lib.inkling_iq3_xxs_project_indexed(
                    ctypes.byref(tensor_view),
                    packed_activations,
                    len(packed_activations),
                    INPUT_WIDTH // 256,
                    TOKENS,
                    ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    TOP_K,
                    projection.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    projection.size,
                )
                if status != 0:
                    raise ValueError(f"indexed projection rejected valid routes at slot {slot}")
                projection_errors = np.abs(
                    projection.astype(np.float64)
                    - upstream_projection.astype(np.float64)
                )
                projection_max = float(np.max(projection_errors))
                if projection_max > PROJECTION_ATOL:
                    raise AssertionError(
                        f"slot {slot}: projection error {projection_max} > {PROJECTION_ATOL}"
                    )

                situ_output = np.empty(upstream_situ.size, dtype=np.float32)
                status = situ_lib.inkling_situ_activate(
                    projection.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    TOKENS * TOP_K,
                    GATE_WIDTH,
                    BETA,
                    LINEAR_BETA,
                    situ_output.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                if status != 0:
                    raise ValueError(f"C SITU operator rejected projection at slot {slot}")
                situ_errors = np.abs(
                    situ_output.astype(np.float64) - upstream_situ.astype(np.float64)
                )
                situ_max = float(np.max(situ_errors))
                if situ_max > SITU_ATOL:
                    raise AssertionError(
                        f"slot {slot}: composed SITU error {situ_max} > {SITU_ATOL}"
                    )
                global_projection_max = max(global_projection_max, projection_max)
                global_situ_max = max(global_situ_max, situ_max)
                projection_squared_error += float(np.sum(projection_errors**2))
                situ_squared_error += float(np.sum(situ_errors**2))
                projection_count += int(projection.size)
                situ_count += int(situ_output.size)
                per_slot.append(
                    {
                        "state_slot": int(slot),
                        "routes": TOKENS * TOP_K,
                        "projection_values": int(projection.size),
                        "situ_values": int(situ_output.size),
                        "projection_bridge_to_upstream_max_error": projection_max,
                        "composed_situ_max_error": situ_max,
                        "composed_situ_rms_error": float(
                            np.sqrt(np.mean(situ_errors**2))
                        ),
                        "packed_activations_sha256": hashlib.sha256(
                            packed_activations
                        ).hexdigest(),
                        "selected_ids_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
                    }
                )
        return {
            "task": "P1.252",
            "model_sha256": model_hash,
            "source_revision": SOURCE_REVISION,
            "p244_trace_sha256": P244_SHA256,
            "p240_trace_sha256": P240_SHA256,
            "iq3_xxs_tensor_sha256": hashlib.sha256(full_payload).hexdigest(),
            "beta": BETA,
            "linear_beta": LINEAR_BETA,
            "projection_tolerance": PROJECTION_ATOL,
            "situ_tolerance": SITU_ATOL,
            "visits": per_slot,
            "routes_validated": len(SLOTS) * TOKENS * TOP_K,
            "projection_outputs_validated": projection_count,
            "situ_outputs_validated": situ_count,
            "projection_max_absolute_error": global_projection_max,
            "projection_rms_error": float(np.sqrt(projection_squared_error / projection_count)),
            "composed_situ_max_absolute_error": global_situ_max,
            "composed_situ_rms_error": float(np.sqrt(situ_squared_error / situ_count)),
            "full_runtime_claim": False,
            "performance_claim": False,
            "gpu_claim": False,
        }
    finally:
        gguf.f.close()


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
    print(
        "PASS composed IQ3_XXS indexed projection + C SITU across "
        f"{result['routes_validated']} routes "
        f"(max SITU error {result['composed_situ_max_absolute_error']:.3g})"
    )


if __name__ == "__main__":
    main()
