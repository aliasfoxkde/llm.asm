#!/usr/bin/env python3
"""Compose project-owned layer-4 expert operators against a pinned capture."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
from pathlib import Path

import numpy as np
from verify_inkling_layer4_iq2_xxs_gate_up import (
    EXPERT_BYTES as IQ2_EXPERT_BYTES,
)
from verify_inkling_layer4_iq2_xxs_gate_up import (
    INPUT_WIDTH as GATE_INPUT_WIDTH,
)
from verify_inkling_layer4_iq2_xxs_gate_up import (
    OUTPUT_WIDTH as GATE_OUTPUT_WIDTH,
)
from verify_inkling_layer4_iq2_xxs_gate_up import (
    TensorRange as IQ2TensorRange,
)
from verify_inkling_layer4_iq2_xxs_gate_up import (
    configure as configure_iq2,
)
from verify_inkling_layer4_iq2_xxs_gate_up import (
    load_weights as load_iq2_weights,
)
from verify_inkling_layer4_iq4_nl_down import (
    EXPERT_BYTES as IQ4_EXPERT_BYTES,
)
from verify_inkling_layer4_iq4_nl_down import (
    INPUT_WIDTH as DOWN_INPUT_WIDTH,
)
from verify_inkling_layer4_iq4_nl_down import (
    OUTPUT_WIDTH as DOWN_OUTPUT_WIDTH,
)
from verify_inkling_layer4_iq4_nl_down import (
    TensorRange as IQ4TensorRange,
)
from verify_inkling_layer4_iq4_nl_down import (
    configure as configure_iq4,
)
from verify_inkling_layer4_iq4_nl_down import (
    load_weights as load_iq4_weights,
)
from verify_inkling_layer4_moe_ffn import (
    MODEL_SHA256,
    SOURCE_REVISION,
    parse_stage,
    read_capture,
)

TOKEN_COUNT = 8
TOP_K = 8
EXPERT_COUNT = 128
ROUTE_COUNT = TOKEN_COUNT * TOP_K
GATE_WIDTH = GATE_OUTPUT_WIDTH // 2
UPSTREAM_TOLERANCE = 1e-3


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def f32_pointer(array: np.ndarray):
    return array.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _configure_situ(path: Path):
    library = ctypes.CDLL(str(path))
    library.inkling_situ_activate.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_float),
    ]
    library.inkling_situ_activate.restype = ctypes.c_int
    return library


def _configure_aggregate(path: Path):
    library = ctypes.CDLL(str(path))
    library.inkling_moe_weighted_aggregate.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
    ]
    library.inkling_moe_weighted_aggregate.restype = ctypes.c_int
    return library


def verify(
    capture: Path,
    gate_input_path: Path,
    gate_weights_path: Path,
    down_weights_path: Path,
    iq2_runtime: Path,
    iq4_runtime: Path,
    situ_library: Path,
    aggregate_library: Path,
    iq4_isa: str = "auto",
) -> dict:
    metadata, stages = read_capture(capture)
    if metadata.get("format") != "inkling-layer4-moe-ffn-v1":
        raise ValueError("unsupported layer-4 FFN capture")
    if metadata.get("source_revision") != SOURCE_REVISION:
        raise ValueError("capture source revision differs from pinned source")

    ids = np.asarray(
        parse_stage("selected_experts", stages["selected_experts"]), dtype=np.int32
    )
    route_weights = np.asarray(
        parse_stage("scaled_weights", stages["scaled_weights"]), dtype=np.float32
    ).reshape(ROUTE_COUNT)
    expected_gate = np.asarray(
        parse_stage("gate_up", stages["gate_up"]), dtype=np.float32
    ).reshape(ROUTE_COUNT, GATE_OUTPUT_WIDTH)
    expected_situ = np.asarray(
        parse_stage("situ", stages["situ"]), dtype=np.float32
    ).reshape(ROUTE_COUNT, DOWN_INPUT_WIDTH)
    expected_down = np.asarray(
        parse_stage("down", stages["down"]), dtype=np.float32
    ).reshape(ROUTE_COUNT, DOWN_OUTPUT_WIDTH)
    expected_weighted = np.asarray(
        parse_stage("weighted_experts", stages["weighted_experts"]), dtype=np.float32
    ).reshape(ROUTE_COUNT, DOWN_OUTPUT_WIDTH)
    expected_output = np.asarray(
        parse_stage("moe_output", stages["moe_output"]), dtype=np.float32
    ).reshape(TOKEN_COUNT, DOWN_OUTPUT_WIDTH)
    if ids.shape != (ROUTE_COUNT,) or np.any(ids < 0) or np.any(ids >= EXPERT_COUNT):
        raise ValueError("capture contains invalid expert IDs")
    if metadata.get("token_count") != str(TOKEN_COUNT):
        raise ValueError("capture token count differs from pinned model trace")

    gate_input_bytes = gate_input_path.read_bytes()
    if len(gate_input_bytes) != TOKEN_COUNT * GATE_INPUT_WIDTH * 4:
        raise ValueError("captured gate input byte size differs from contract")
    gate_inputs = np.frombuffer(gate_input_bytes, dtype="<f4").reshape(
        TOKEN_COUNT, GATE_INPUT_WIDTH
    )
    gate_payloads = load_iq2_weights(gate_weights_path, set(map(int, ids)))
    down_payloads = load_iq4_weights(down_weights_path, set(map(int, ids)))
    iq2 = configure_iq2(iq2_runtime.resolve())
    iq4 = configure_iq4(iq4_runtime.resolve())
    iq4.inkling_iq4_nl_project_range_isa.argtypes = [
        ctypes.POINTER(IQ4TensorRange),
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    iq4.inkling_iq4_nl_project_range_isa.restype = ctypes.c_int
    isa_id = {"auto": 0, "scalar": 1, "ssse3": 2}[iq4_isa]
    situ = _configure_situ(situ_library.resolve())
    aggregate = _configure_aggregate(aggregate_library.resolve())

    gate_outputs = np.empty_like(expected_gate)
    for token in range(TOKEN_COUNT):
        activation = np.ascontiguousarray(gate_inputs[token], dtype=np.float32)
        q8_size = GATE_INPUT_WIDTH // 256 * 292
        q8 = ctypes.create_string_buffer(q8_size)
        if iq2.inkling_iq2_xxs_quantize_q8_k(
            f32_pointer(activation), GATE_INPUT_WIDTH, q8, q8_size
        ):
            raise RuntimeError(f"Q8_K pack failed at token {token}")
        for route in range(TOP_K):
            index = token * TOP_K + route
            weights = ctypes.create_string_buffer(gate_payloads[int(ids[index])])
            view = IQ2TensorRange(
                16,
                2,
                (ctypes.c_uint64 * 2)(GATE_INPUT_WIDTH, GATE_OUTPUT_WIDTH),
                IQ2_EXPERT_BYTES,
                0,
                GATE_OUTPUT_WIDTH,
                IQ2_EXPERT_BYTES,
                ctypes.addressof(weights),
            )
            if iq2.inkling_iq2_xxs_project_range(
                ctypes.byref(view),
                q8,
                GATE_INPUT_WIDTH // 256,
                f32_pointer(gate_outputs[index]),
            ):
                raise RuntimeError(f"IQ2_XXS projection failed at route {index}")

    situ_outputs = np.empty((ROUTE_COUNT, GATE_WIDTH), dtype=np.float32)
    if situ.inkling_situ_activate(
        f32_pointer(gate_outputs),
        ROUTE_COUNT,
        GATE_WIDTH,
        4.0,
        25.0,
        f32_pointer(situ_outputs),
    ):
        raise RuntimeError("project SiTU activation failed")

    down_outputs = np.empty_like(expected_down)
    for route, expert in enumerate(ids):
        activation = np.ascontiguousarray(situ_outputs[route], dtype=np.float32)
        q8_size = DOWN_INPUT_WIDTH // 32 * 34
        q8 = ctypes.create_string_buffer(q8_size)
        if iq4.inkling_iq4_nl_quantize_q8_0(
            f32_pointer(activation), DOWN_INPUT_WIDTH, q8, q8_size
        ):
            raise RuntimeError(f"Q8_0 pack failed at route {route}")
        weights = ctypes.create_string_buffer(down_payloads[int(expert)])
        view = IQ4TensorRange(
            20,
            2,
            (ctypes.c_uint64 * 2)(DOWN_INPUT_WIDTH, DOWN_OUTPUT_WIDTH),
            IQ4_EXPERT_BYTES,
            0,
            DOWN_OUTPUT_WIDTH,
            IQ4_EXPERT_BYTES,
            ctypes.addressof(weights),
        )
        if iq4.inkling_iq4_nl_project_range_isa(
            ctypes.byref(view),
            q8,
            DOWN_INPUT_WIDTH // 32,
            f32_pointer(down_outputs[route]),
            isa_id,
        ):
            raise RuntimeError(f"IQ4_NL projection failed at route {route}")

    weighted = down_outputs * route_weights[:, None]
    output = np.empty((TOKEN_COUNT, DOWN_OUTPUT_WIDTH), dtype=np.float32)
    if aggregate.inkling_moe_weighted_aggregate(
        f32_pointer(down_outputs),
        f32_pointer(route_weights),
        ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        TOKEN_COUNT,
        TOP_K,
        EXPERT_COUNT,
        DOWN_OUTPUT_WIDTH,
        f32_pointer(output),
    ):
        raise RuntimeError("project route aggregation failed")

    errors = {
        "gate_up_max_abs": float(np.max(np.abs(gate_outputs - expected_gate))),
        "situ_max_abs": float(np.max(np.abs(situ_outputs - expected_situ))),
        "down_max_abs": float(np.max(np.abs(down_outputs - expected_down))),
        "weighted_max_abs": float(np.max(np.abs(weighted - expected_weighted))),
        "moe_output_max_abs": float(np.max(np.abs(output - expected_output))),
    }
    if max(errors.values()) > UPSTREAM_TOLERANCE:
        raise AssertionError(f"project chain exceeds {UPSTREAM_TOLERANCE}: {errors}")
    return {
        "task": "P1.436",
        "result": "PASS composed project-owned layer-4 expert FFN",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "capture_sha256": sha256(capture),
        "gate_input_sha256": sha256(gate_input_path),
        "gate_weight_export_sha256": sha256(gate_weights_path),
        "down_weight_export_sha256": sha256(down_weights_path),
        "runtime_hashes": {
            "iq2_xxs": sha256(iq2_runtime),
            "iq4_nl": sha256(iq4_runtime),
            "situ": sha256(situ_library),
            "aggregate": sha256(aggregate_library),
        },
        "route_count": ROUTE_COUNT,
        "iq4_isa": iq4_isa,
        "down_output_sha256": hashlib.sha256(down_outputs.tobytes()).hexdigest(),
        "weighted_output_sha256": hashlib.sha256(weighted.tobytes()).hexdigest(),
        "moe_output_sha256": hashlib.sha256(output.tobytes()).hexdigest(),
        "unique_expert_count": len(set(map(int, ids))),
        "upstream_tolerance": UPSTREAM_TOLERANCE,
        "intermediate_max_absolute_errors": errors,
        "complete_runtime_claim": False,
        "performance_claim": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "capture",
        "gate-input",
        "gate-weights",
        "down-weights",
        "iq2-runtime",
        "iq4-runtime",
        "situ-library",
        "aggregate-library",
        "out",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument(
        "--iq4-isa", choices=("auto", "scalar", "ssse3"), default="auto"
    )
    args = parser.parse_args()
    result = verify(
        args.capture,
        args.gate_input,
        args.gate_weights,
        args.down_weights,
        args.iq2_runtime,
        args.iq4_runtime,
        args.situ_library,
        args.aggregate_library,
        args.iq4_isa,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
