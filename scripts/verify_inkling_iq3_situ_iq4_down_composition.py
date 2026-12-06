#!/usr/bin/env python3
"""Compose actual IQ3_XXS gate/up, SITU and IQ4_NL down CPU operators."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
from ggml_q8_k import quantize_q8_k
from inkling_tensor_views import InklingTensorCatalog, VerifiedTensorPayloads
from verify_inkling_ffn_situ_down_projection_bridge import P185_SHA256
from verify_inkling_iq3_xxs_situ_composition import (
    BETA,
    EXPERTS,
    GATE_WIDTH,
    INPUT_WIDTH,
    LINEAR_BETA,
    MODEL_SHA256,
    P240_SHA256,
    P244_SHA256,
    SLOTS,
    SOURCE_REVISION,
    TOKENS,
    TOP_K,
    IndexedTensor,
    build_operators,
    parse,
    sha256,
)
from verify_inkling_iq4_nl_moe_multitoken_projection import parse_capture, values

OUTPUT_WIDTH = 2304
DOWN_ATOL = 0.005
GGML_IQ3_XXS = 18
GGML_IQ4_NL = 20


def build_down_library(directory: Path) -> ctypes.CDLL:
    root = Path(__file__).resolve().parents[1]
    asm_objects = []
    for name in ("iq4_nl_matmul", "math_scalar"):
        obj = directory / f"{name}.o"
        subprocess.run(
            ["nasm", "-f", "elf64", str(root / f"shared/{name}.asm"), "-o", str(obj)],
            check=True,
        )
        asm_objects.append(str(obj))
    library = directory / "libinkling_iq4_dispatch.so"
    subprocess.run(
        [
            "cc",
            "-std=gnu11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-ffp-contract=off",
            "-march=x86-64",
            "-fno-tree-vectorize",
            "-mno-avx",
            "-mno-avx2",
            "-mno-fma",
            "-mno-f16c",
            "-shared",
            "-fPIC",
            str(root / "shared/inkling_iq4_nl_runtime.c"),
            str(root / "shared/inkling_iq4_nl_dispatch.c"),
            str(root / "shared/inkling_moe_dispatch.c"),
            *asm_objects,
            "-lm",
            "-o",
            str(library),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(library))
    fn = lib.inkling_iq4_nl_dispatch_project
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    fn.restype = ctypes.c_int
    return lib


def validate(
    model: Path,
    gate_trace: Path,
    situ_trace: Path,
    down_trace: Path,
    down_projection_consumer: Callable[[str, np.ndarray, np.ndarray], dict]
    | None = None,
    activation_overrides: dict[str, np.ndarray] | None = None,
    route_ids_overrides: dict[str, np.ndarray] | None = None,
) -> dict:
    if sha256(model) != MODEL_SHA256:
        raise ValueError("model hash mismatch")
    if sha256(gate_trace) != P244_SHA256 or sha256(situ_trace) != P240_SHA256:
        raise ValueError("P1.244/P1.240 capture hash mismatch")
    if sha256(down_trace) != P185_SHA256:
        raise ValueError("P1.185 route trace hash mismatch")
    gate_meta, gate_visits = parse(gate_trace, "inkling-ffn-gate-up-input-capture-v1")
    situ_meta, situ_visits = parse(situ_trace, "inkling-ffn-situ-capture-v1")
    for meta in (gate_meta, situ_meta):
        if meta.get("source_revision") != SOURCE_REVISION or meta.get(
            "prompt_token_count"
        ) != str(TOKENS):
            raise ValueError("source revision or prompt metadata mismatch")
    _, down_records = parse_capture(down_trace)
    down_records = [
        r for r in down_records if r.get("weight_name") == "blk.11.ffn_down_exps.weight"
    ]
    if len(down_records) != len(SLOTS):
        raise ValueError("expected exactly three layer-11 down captures")

    repo = Path(__file__).resolve().parents[1]
    evidence = repo / "docs/history/evidence"
    catalog = InklingTensorCatalog.from_evidence(
        json.loads((evidence / "2026-12-04-inkling-model-manifest.json").read_text()),
        json.loads((evidence / "2026-12-04-t5500-inkling-iq3s-runtime-tensors.json").read_text()),
        json.loads((evidence / "2026-12-05-p1-132-inkling-sidecar-v1.json").read_text()),
        json.loads((evidence / "2026-12-05-p1-122-inkling-tensor-role-map.json").read_text()),
    )
    up_view = catalog.get("blk.11.ffn_gate_up_exps.weight")
    down_view = catalog.get("blk.11.ffn_down_exps.weight")
    up_bytes = EXPERTS * INPUT_WIDTH * INPUT_WIDTH // 256 * 98
    down_bytes = EXPERTS * OUTPUT_WIDTH * (GATE_WIDTH // 32) * 18
    if (
        up_view.ggml_type_id != GGML_IQ3_XXS
        or up_view.rank != 3
        or up_view.shape != (INPUT_WIDTH, INPUT_WIDTH, EXPERTS)
        or up_view.byte_size != up_bytes
    ):
        raise ValueError("IQ3_XXS gate/up catalog descriptor mismatch")
    if (
        down_view.ggml_type_id != GGML_IQ4_NL
        or down_view.rank != 3
        or down_view.shape != (GATE_WIDTH, OUTPUT_WIDTH, EXPERTS)
        or down_view.byte_size != down_bytes
    ):
        raise ValueError("IQ4_NL down catalog descriptor mismatch")

    with VerifiedTensorPayloads(catalog, str(model)) as payload_reader:
        up_payload = payload_reader.read_range(up_view.name, 0, up_view.byte_size)
        down_payload = payload_reader.read_range(down_view.name, 0, down_view.byte_size)
        if len(up_payload) != up_view.byte_size or len(down_payload) != down_view.byte_size:
            raise ValueError("validated catalog returned a truncated model tensor")
        slots = []
        down_sq = 0.0
        down_count = 0
        down_max = 0.0
        with tempfile.TemporaryDirectory(prefix="p1-254-situ-down-") as tmp:
            tmp_path = Path(tmp)
            up_lib, situ_lib = build_operators(tmp_path)
            down_lib = build_down_library(tmp_path)
            down_buffer = ctypes.create_string_buffer(down_payload)
            up_buffer = ctypes.create_string_buffer(up_payload)
            indexed_up_view = IndexedTensor(
                GGML_IQ3_XXS,
                3,
                (ctypes.c_uint64 * 3)(INPUT_WIDTH, INPUT_WIDTH, EXPERTS),
                up_bytes,
                up_bytes,
                ctypes.cast(up_buffer, ctypes.c_void_p),
            )
            for slot in SLOTS:
                roles = gate_visits[slot]["roles"]
                situroles = situ_visits[slot]["roles"]
                captured_activation = roles["gate_up_activation_input"]["values"].reshape(
                    TOKENS, INPUT_WIDTH
                )
                if activation_overrides is not None and slot in activation_overrides:
                    activation = np.ascontiguousarray(
                        activation_overrides[slot], dtype=np.float32
                    ).reshape(TOKENS, INPUT_WIDTH)
                    if activation.tobytes() != captured_activation.tobytes():
                        raise ValueError(
                            f"computed activation differs from pinned gate/up input at slot {slot}"
                        )
                else:
                    activation = captured_activation
                captured_ids = np.ascontiguousarray(
                    roles["selected_experts"]["values"].reshape(TOKENS, TOP_K), dtype=np.int32
                )
                ids = np.ascontiguousarray(
                    route_ids_overrides[slot] if route_ids_overrides is not None
                    else captured_ids, dtype=np.int32,
                ).reshape(TOKENS, TOP_K)
                if ids.tobytes() != captured_ids.tobytes():
                    raise ValueError(f"computed CPU top-k differs from P1.240 routes at slot {slot}")
                packed = b"".join(quantize_q8_k(token) for token in activation)
                projection = np.empty(TOKENS * TOP_K * INPUT_WIDTH, np.float32)
                status = up_lib.inkling_iq3_xxs_project_indexed(
                    ctypes.byref(indexed_up_view),
                    packed,
                    len(packed),
                    INPUT_WIDTH // 256,
                    TOKENS,
                    ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    TOP_K,
                    projection.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    projection.size,
                )
                if status:
                    raise ValueError(
                        f"IQ3 indexed projection failed at slot {slot}: {status}"
                    )
                situ = np.empty(TOKENS * TOP_K * GATE_WIDTH, np.float32)
                status = situ_lib.inkling_situ_activate(
                    projection.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    TOKENS * TOP_K,
                    GATE_WIDTH,
                    BETA,
                    LINEAR_BETA,
                    situ.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                if status:
                    raise ValueError(f"SITU failed at slot {slot}: {status}")
                ref_situ = situroles["situ_output"]["values"]
                situ_max = float(
                    np.max(
                        np.abs(situ.astype(np.float64) - ref_situ.astype(np.float64))
                    )
                )
                if situ_max > 2e-6:
                    raise AssertionError(f"slot {slot}: SITU max error {situ_max}")
                # Locate and validate the corresponding P1.185 route capture by exact activation bytes.
                record = next(
                    (
                        r
                        for r in down_records
                        if values(r["activation_hex"]).tobytes() == ref_situ.tobytes()
                    ),
                    None,
                )
                if record is None:
                    raise ValueError(f"P1.185 activation missing for slot {slot}")
                reference_ids = np.asarray(
                    [int(v) for v in record["expert_ids"].split(",")], dtype=np.int32
                ).reshape(TOKENS, TOP_K)
                if ids.tobytes() != reference_ids.tobytes():
                    raise ValueError(
                        f"P1.231 expert IDs differ from P1.185 routes at slot {slot}"
                    )
                expected = values(record["projection_hex"]).reshape(
                    TOKENS, TOP_K, OUTPUT_WIDTH
                )
                out = np.empty(TOKENS * TOP_K * OUTPUT_WIDTH, np.float32)
                active = ctypes.c_uint64()
                inactive = ctypes.c_uint64()
                status = down_lib.inkling_iq4_nl_dispatch_project(
                    ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    EXPERTS,
                    TOP_K,
                    TOKENS,
                    GATE_WIDTH,
                    OUTPUT_WIDTH,
                    down_buffer,
                    down_bytes,
                    situ.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.byref(active),
                    ctypes.byref(inactive),
                )
                if status:
                    raise ValueError(f"IQ4_NL dispatch failed at slot {slot}: {status}")
                errors = np.abs(
                    out.reshape(TOKENS, TOP_K, OUTPUT_WIDTH).astype(np.float64)
                    - expected.astype(np.float64)
                )
                max_error = float(errors.max())
                if max_error > DOWN_ATOL:
                    raise AssertionError(
                        f"slot {slot}: down error {max_error} > {DOWN_ATOL}"
                    )
                downstream = (
                    down_projection_consumer(
                        slot, ids, out.reshape(TOKENS, TOP_K, OUTPUT_WIDTH)
                    )
                    if down_projection_consumer is not None
                    else None
                )
                slots.append(
                    {
                        "state_slot": int(slot),
                        "active_routes": active.value,
                        "inactive_routes": inactive.value,
                        "situ_max_error": situ_max,
                        "down_outputs": int(out.size),
                        "down_max_error": max_error,
                        "down_rms_error": float(np.sqrt(np.mean(errors**2))),
                        "reference_activation_bitwise": True,
                        "selected_ids_bitwise": True,
                        **(
                            {"downstream_aggregation": downstream}
                            if downstream is not None
                            else {}
                        ),
                    }
                )
                down_sq += float(np.sum(errors**2))
                down_count += int(errors.size)
                down_max = max(down_max, max_error)
        return {
            "task": "P1.254",
            "model_sha256": MODEL_SHA256,
            "p244_trace_sha256": P244_SHA256,
            "p240_trace_sha256": P240_SHA256,
            "p185_trace_sha256": P185_SHA256,
            "iq3_tensor_sha256": hashlib.sha256(up_payload).hexdigest(),
            "iq4_nl_tensor_sha256": hashlib.sha256(down_payload).hexdigest(),
            "visits": slots,
            "routes_validated": len(SLOTS) * TOKENS * TOP_K,
            "down_outputs_validated": down_count,
            "down_max_absolute_error": down_max,
            "down_rms_error": float(np.sqrt(down_sq / down_count)),
            "tolerance": DOWN_ATOL,
            "full_runtime_claim": False,
            "performance_claim": False,
            "gpu_claim": False,
        }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--gate-up-trace", type=Path, required=True)
    p.add_argument("--situ-trace", type=Path, required=True)
    p.add_argument("--down-trace", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = validate(args.model, args.gate_up_trace, args.situ_trace, args.down_trace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS P1.254 composed IQ3_XXS + SITU + IQ4_NL: {result['routes_validated']} routes, {result['down_outputs_validated']} values, max error {result['down_max_absolute_error']:.6g}"
    )


if __name__ == "__main__":
    main()
