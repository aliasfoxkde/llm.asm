#!/usr/bin/env python3
"""Validate the pinned later-pass FFN controller projection sidecar."""

from __future__ import annotations

import argparse
import ctypes
import gzip
import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from inkling_tensor_views import InklingTensorCatalog, VerifiedTensorPayloads
from verify_inkling_ffn_multivisit_mix import parse as parse_control

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
EXPECTED = {
    "normalized_controller_input": ("RESHAPE", (4608, 8, 1, 1), 36_864),
    "controller_down_output": ("MUL_MAT", (64, 8, 1, 1), 512),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_control(path: Path) -> bytes:
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as stream:
            return stream.read()
    return path.read_bytes()


def parse(path: Path) -> tuple[dict[str, str], dict[str, dict[str, dict[str, object]]]]:
    metadata: dict[str, str] = {}
    visits: dict[str, dict[str, dict[str, object]]] = {}
    current_slot: str | None = None
    current_role: str | None = None
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            lines = stream.read().splitlines()
    else:
        lines = path.read_text().splitlines()
    for raw_line in lines:
        key, _, value = raw_line.partition("\t")
        if key == "visit":
            current_slot = value
            if current_slot in visits:
                raise ValueError(f"duplicate visit {current_slot}")
            visits[current_slot] = {}
            current_role = None
        elif key == "visit_end":
            current_slot = None
            current_role = None
        elif key == "role":
            if current_slot is None:
                raise ValueError("role outside visit")
            current_role = value
            if current_role in visits[current_slot]:
                raise ValueError(f"duplicate role {current_role} at slot {current_slot}")
            visits[current_slot][current_role] = {}
        elif current_role is not None:
            if key == "values_hex":
                visits[current_slot][current_role][key] = value  # type: ignore[index]
            else:
                visits[current_slot][current_role][key] = value  # type: ignore[index]
        elif current_slot is None:
            metadata[key] = value
        else:
            raise ValueError(f"unexpected visit field {key}")
    return metadata, visits


def ptr(values: np.ndarray):
    return values.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def load_catalog_payloads(
    model: Path, expected: dict[str, tuple[int, ...]]
) -> dict[str, tuple[np.ndarray, dict]]:
    root = Path(__file__).resolve().parents[1]
    evidence = root / "docs/history/evidence"
    catalog = InklingTensorCatalog.from_evidence(
        json.loads((evidence / "2026-12-04-inkling-model-manifest.json").read_text()),
        json.loads((evidence / "2026-12-04-t5500-inkling-iq3s-runtime-tensors.json").read_text()),
        json.loads((evidence / "2026-12-05-p1-132-inkling-sidecar-v1.json").read_text()),
        json.loads((evidence / "2026-12-05-p1-122-inkling-tensor-role-map.json").read_text()),
    )
    views = {name: catalog.get(name) for name in expected}
    for name, view in views.items():
        expected_shape = expected[name]
        expected_bytes = math.prod(expected_shape) * 4
        if (view.ggml_type_id, view.rank, view.shape, view.byte_size) != (
            0,
            len(expected_shape),
            expected_shape,
            expected_bytes,
        ):
            raise ValueError(f"{name} catalog descriptor mismatch")
    with VerifiedTensorPayloads(catalog, str(model)) as reader:
        payloads = {
            name: reader.read_range(name, 0, view.byte_size) for name, view in views.items()
        }
    results = {}
    for name, view in views.items():
        payload = payloads[name]
        if len(payload) != view.byte_size:
            raise ValueError(f"{name} payload length mismatch")
        matrix = np.frombuffer(payload, dtype="<f4").reshape(tuple(reversed(expected[name]))).copy()
        results[name] = (
            matrix,
            {
                "name": view.name,
                "ggml_type_id": view.ggml_type_id,
                "rank": view.rank,
                "shape": list(view.shape),
                "byte_size": view.byte_size,
                "offset": view.offset,
                "payload_sha256": hashlib.sha256(payload).hexdigest(),
            },
        )
    return results


def load_catalog_payload(
    model: Path, name: str, expected_shape: tuple[int, ...]
) -> tuple[np.ndarray, dict]:
    return load_catalog_payloads(model, {name: expected_shape})[name]


def load_down_payload(model: Path) -> tuple[np.ndarray, dict]:
    return load_catalog_payload(model, "blk.11.loop_ffn_ctrl_down.weight", (4608, 64))


def validate(
    model: Path,
    sidecar: Path,
    control_trace: Path,
    baseline_control_trace: Path,
    upstream_cpu_library: Path,
) -> dict:
    if sha256(model) != MODEL_SHA256:
        raise ValueError("pinned model hash mismatch")
    primary_bytes = read_control(control_trace)
    baseline_bytes = read_control(baseline_control_trace)
    if primary_bytes != baseline_bytes:
        raise AssertionError("adding the controller sidecar changed the existing v2 trace")
    metadata, visits = parse(sidecar)
    if (
        metadata.get("format") != "inkling-ffn-controller-projection-v1"
        or metadata.get("source_revision") != SOURCE_REVISION
        or metadata.get("prompt_token_count") != "8"
        or metadata.get("state_slots") != "29,41"
        or set(visits) != {"29", "41"}
    ):
        raise ValueError("controller projection sidecar metadata mismatch")

    summaries = []
    _, control_visits = parse_control(control_trace, "inkling-ffn-control-capture-v2")
    down_weights, down_descriptor = load_down_payload(model)
    upstream = ctypes.CDLL(str(upstream_cpu_library))
    ggml_dot = upstream.ggml_vec_dot_f32
    float_pointer = ctypes.POINTER(ctypes.c_float)
    ggml_dot.argtypes = [
        ctypes.c_int,
        float_pointer,
        ctypes.c_size_t,
        float_pointer,
        ctypes.c_size_t,
        float_pointer,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    with tempfile.TemporaryDirectory(prefix="p1-281-controller-rms-") as directory:
        norm_path = Path(directory) / "libinkling_norm.so"
        root = Path(__file__).resolve().parents[1]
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
                str(root / "shared/inkling_norm.c"),
                "-lm",
                "-o",
                str(norm_path),
            ],
            check=True,
        )
        norm_lib = ctypes.CDLL(str(norm_path))
        rms_norm = norm_lib.inkling_rms_norm_apply
        rms_norm.argtypes = [
            float_pointer,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_float,
            float_pointer,
        ]
        rms_norm.restype = ctypes.c_int
    for slot in ("29", "41"):
        if set(visits[slot]) != set(EXPECTED):
            raise ValueError(f"controller projection roles differ at slot {slot}")
        result = {"state_slot": int(slot), "roles": {}}
        for role, (expected_op, expected_shape, expected_count) in EXPECTED.items():
            record = visits[slot][role]
            if record.get("op") != expected_op or record.get("type") != "f32":
                raise ValueError(f"{role} op/type mismatch at slot {slot}")
            shape = tuple(int(value) for value in str(record.get("shape", "")).split(","))
            if shape != expected_shape:
                raise ValueError(f"{role} shape mismatch at slot {slot}: {shape}")
            raw_values = str(record.get("values_hex", ""))
            values = [float.fromhex(value) for value in raw_values.split(",")]
            if len(values) != expected_count or not all(math.isfinite(value) for value in values):
                raise ValueError(f"{role} value count or finiteness mismatch at slot {slot}")
            result["roles"][role] = {  # type: ignore[index]
                "node_name": record.get("node_name", ""),
                "op": expected_op,
                "shape": list(shape),
                "elements": len(values),
                "finite": True,
            }
        ref = control_visits[slot]
        expected_rows = np.empty((16, 2304), dtype=np.float32)
        expected_rows[0::2] = ref["mixed_cur"]["values"].reshape(8, 2304)
        expected_rows[1::2] = ref["message"]["values"].reshape(8, 2304)
        normalized_rows = np.empty_like(expected_rows)
        if rms_norm(ptr(expected_rows), 16, 2304, np.float32(1e-6), ptr(normalized_rows)):
            raise ValueError(f"C RMS rejected controller input at slot {slot}")
        normalized = normalized_rows.reshape(8, 2, 2304).reshape(8, 4608)
        captured_normalized = np.fromiter(
            (
                float.fromhex(value)
                for value in str(visits[slot]["normalized_controller_input"]["values_hex"]).split(
                    ","
                )
            ),
            dtype=np.float32,
            count=36_864,
        ).reshape(8, 4608)
        if normalized.tobytes() != captured_normalized.tobytes():
            raise AssertionError(f"C RMS controller input differs bytewise at slot {slot}")

        expected_down = np.empty((8, 64), dtype=np.float32)
        for token in range(8):
            for row in range(64):
                output = np.zeros(1, dtype=np.float32)
                ggml_dot(
                    4608, ptr(output), 0, ptr(down_weights[row]), 0, ptr(normalized[token]), 0, 1
                )
                expected_down[token, row] = output[0]
        captured_down = np.fromiter(
            (
                float.fromhex(value)
                for value in str(visits[slot]["controller_down_output"]["values_hex"]).split(",")
            ),
            dtype=np.float32,
            count=512,
        ).reshape(8, 64)
        delta = np.abs(expected_down - captured_down)
        max_abs = float(delta.max())
        if max_abs > 5e-6:
            raise AssertionError(
                f"pinned ggml F32 ctrl_down dot exceeds 5e-6 absolute tolerance "
                f"at slot {slot}: max abs {max_abs:.9g}"
            )
        result["normalized_controller_input_bitwise_oracle"] = True
        result["ctrl_down_output_ggml_oracle_max_abs"] = max_abs
        result["ctrl_down_output_ggml_oracle_bitwise"] = max_abs == 0.0
        summaries.append(result)
    return {
        "task": "P1.281",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "sidecar_sha256": sha256(sidecar),
        "existing_control_trace_preserved_bytewise": True,
        "visits": summaries,
        "catalog_bound_ctrl_down": down_descriptor,
        "arithmetic_oracle_claim": "C RMS bitwise; pinned ggml_vec_dot_f32 ctrl_down within 5e-6 absolute",
        "full_runtime_claim": False,
        "gpu_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--sidecar", type=Path, required=True)
    parser.add_argument("--control-trace", type=Path, required=True)
    parser.add_argument("--baseline-control-trace", type=Path, required=True)
    parser.add_argument("--upstream-cpu-library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(
        args.model,
        args.sidecar,
        args.control_trace,
        args.baseline_control_trace,
        args.upstream_cpu_library,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        "PASS controller graph capture, C RMS, bounded pinned ggml ctrl_down arithmetic, and unchanged v2 trace"
    )


if __name__ == "__main__":
    main()
