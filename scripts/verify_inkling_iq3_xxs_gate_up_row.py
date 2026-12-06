"""Validate actual IQ3_XXS gate/up rows against a pinned CPU graph capture."""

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
    INPUT_WIDTH,
    MODEL_SHA256,
    SLOTS,
    SOURCE_REVISION,
    TOKENS,
    parse,
)

TRACE_SHA256 = "3782a746e1859e10a48256199c18b310dd9eb85ed746cb4172d9409368227c71"
EXPERT_COUNT = 128
ROWS_TO_CHECK = (0, 1, 127, 575, 1151, 2303)
ATOL = 1e-5


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class TensorRange(ctypes.Structure):
    _fields_ = [
        ("ggml_type_id", ctypes.c_uint32),
        ("rank", ctypes.c_uint32),
        ("dimensions", ctypes.c_uint64 * 2),
        ("tensor_byte_size", ctypes.c_uint64),
        ("first_row", ctypes.c_uint64),
        ("row_count", ctypes.c_uint64),
        ("payload_byte_size", ctypes.c_uint64),
        ("row_payload", ctypes.c_void_p),
    ]


class IndexedTensor(ctypes.Structure):
    _fields_ = [
        ("ggml_type_id", ctypes.c_uint32),
        ("rank", ctypes.c_uint32),
        ("dimensions", ctypes.c_uint64 * 3),
        ("tensor_byte_size", ctypes.c_uint64),
        ("payload_byte_size", ctypes.c_uint64),
        ("weight_payload", ctypes.c_void_p),
    ]


def build_operator(directory: Path) -> ctypes.CDLL:
    root = Path(__file__).resolve().parents[1]
    library = directory / "libinkling_iq3_xxs_q8_k.so"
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
            str(root / "shared/inkling_iq3_xxs_q8_k_runtime.c"),
            "-o",
            str(library),
        ],
        check=True,
    )
    operator = ctypes.CDLL(str(library))
    function = operator.inkling_iq3_xxs_q8_k_row_dot
    function.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
    ]
    function.restype = ctypes.c_int
    project = operator.inkling_iq3_xxs_project_range
    project.argtypes = [
        ctypes.POINTER(TensorRange),
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
    ]
    project.restype = ctypes.c_int
    indexed = operator.inkling_iq3_xxs_project_indexed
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
    return operator


def validate_indexed_routes(
    gguf: GGUF,
    tensor: dict,
    visits: dict,
    model_hash: str,
    visit_slots: tuple[str, ...],
) -> dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="p1-248-iq3-xxs-") as temp:
        operator = build_operator(Path(temp))
        gguf.f.seek(tensor["start"])
        full_payload = gguf.f.read(tensor["nbytes"])
        if len(full_payload) != tensor["nbytes"]:
            raise ValueError("truncated IQ3_XXS tensor payload")
        tensor_view = IndexedTensor(
            GGML_IQ3_XXS,
            3,
            (ctypes.c_uint64 * 3)(INPUT_WIDTH, INPUT_WIDTH, EXPERT_COUNT),
            tensor["nbytes"],
            tensor["nbytes"],
            ctypes.cast(ctypes.c_char_p(full_payload), ctypes.c_void_p),
        )
        packed_records = []
        outputs_total = 0
        global_max_error = 0.0
        global_squared_error = 0.0
        worst_result: dict[str, object] | None = None
        unique_experts: set[int] = set()
        for slot in visit_slots:
            roles = visits[slot]["roles"]
            activation = roles["gate_up_activation_input"]["values"].reshape(
                TOKENS, INPUT_WIDTH
            )
            expert_ids = roles["selected_experts"]["values"].reshape(TOKENS, 8)
            expected = roles["gate_up_projection"]["values"].reshape(
                TOKENS, 8, INPUT_WIDTH
            )
            packed_activations = b"".join(
                quantize_q8_k(token_activation) for token_activation in activation
            )
            packed_ids = np.ascontiguousarray(expert_ids, dtype=np.int32)
            actual = np.empty(expected.size, dtype=np.float32)
            status = operator.inkling_iq3_xxs_project_indexed(
                ctypes.byref(tensor_view),
                packed_activations,
                len(packed_activations),
                INPUT_WIDTH // 256,
                TOKENS,
                packed_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                8,
                actual.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                actual.size,
            )
            if status != 0:
                raise ValueError(f"IQ3_XXS indexed API rejected valid routes at slot {slot}")
            actual = actual.reshape(TOKENS, 8, INPUT_WIDTH)
            errors = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
            max_error = float(np.max(errors))
            if max_error > ATOL:
                worst = tuple(int(i) for i in np.unravel_index(np.argmax(errors), errors.shape))
                raise AssertionError(
                    f"slot {slot} token/route/row {worst}: error {max_error} > {ATOL}"
                )
            worst_position = tuple(
                int(i) for i in np.unravel_index(np.argmax(errors), errors.shape)
            )
            if max_error > global_max_error:
                global_max_error = max_error
                worst_result = {
                    "state_slot": int(slot),
                    "token_index": worst_position[0],
                    "route_index": worst_position[1],
                    "output_row": worst_position[2],
                    "absolute_error": max_error,
                }
            global_squared_error += float(np.sum(errors * errors))
            outputs_total += int(actual.size)
            unique_experts.update(int(value) for value in np.unique(packed_ids))
            packed_records.append(
                {
                    "state_slot": int(slot),
                    "route_count": TOKENS * 8,
                    "output_count": int(actual.size),
                    "packed_activations_sha256": hashlib.sha256(
                        packed_activations
                    ).hexdigest(),
                    "selected_ids_sha256": hashlib.sha256(packed_ids.tobytes()).hexdigest(),
                    "maximum_absolute_error": max_error,
                    "rms_error": float(np.sqrt(np.mean(errors * errors))),
                    "worst_token_route_row": list(worst_position),
                }
            )
        mean_squared_error = global_squared_error / outputs_total
        return {
            "task": "P1.249" if len(visit_slots) > 1 else "P1.248",
            "model_sha256": model_hash,
            "source_revision": SOURCE_REVISION,
            "trace_sha256": TRACE_SHA256,
            "full_tensor_payload_sha256": hashlib.sha256(full_payload).hexdigest(),
            "input_width": INPUT_WIDTH,
            "token_count_per_visit": TOKENS,
            "top_k": 8,
            "routes_per_visit": TOKENS * 8,
            "visits": packed_records,
            "total_outputs_validated": outputs_total,
            "unique_expert_count": len(unique_experts),
            "unique_expert_ids": sorted(unique_experts),
            "maximum_absolute_error": global_max_error,
            "rms_error": float(np.sqrt(mean_squared_error)),
            "worst_result": worst_result,
            "tolerance": ATOL,
            "full_runtime_claim": False,
            "performance_claim": False,
            "gpu_claim": False,
        }


def validate(
    model: Path,
    trace: Path,
    all_rows: bool = False,
    all_routes: bool = False,
    all_visits: bool = False,
) -> dict[str, object]:
    if all_rows and all_routes:
        raise ValueError("choose either --all-rows or --all-routes")
    if all_visits and not all_routes:
        raise ValueError("--all-visits requires --all-routes")
    model_hash = sha256(model)
    if model_hash != MODEL_SHA256:
        raise ValueError("pinned Inkling model SHA-256 mismatch")
    if sha256(trace) != TRACE_SHA256:
        raise ValueError("P1.244 gate/up input trace hash mismatch")
    metadata, visits = parse(trace, "inkling-ffn-gate-up-input-capture-v1")
    if (
        metadata.get("source_revision") != SOURCE_REVISION
        or metadata.get("prompt_token_count") != str(TOKENS)
        or metadata.get("state_slots") != ",".join(SLOTS)
        or set(visits) != set(SLOTS)
    ):
        raise ValueError("pinned P1.244 graph trace contract mismatch")

    gguf = GGUF(str(model))
    try:
        tensor = gguf.tensors.get("blk.11.ffn_gate_up_exps.weight")
        expected_nbytes = EXPERT_COUNT * INPUT_WIDTH * INPUT_WIDTH // 256 * 98
        if (
            tensor is None
            or tensor["type"] != GGML_IQ3_XXS
            or tensor["shape"] != (EXPERT_COUNT, INPUT_WIDTH, INPUT_WIDTH)
            or tensor["nbytes"] != expected_nbytes
        ):
            raise ValueError("pinned IQ3_XXS weight tensor contract mismatch")

        if all_routes:
            route_slots = SLOTS if all_visits else (SLOTS[0],)
            return validate_indexed_routes(
                gguf, tensor, visits, model_hash, route_slots
            )

        slot = SLOTS[0]
        roles = visits[slot]["roles"]
        activation = roles["gate_up_activation_input"]["values"].reshape(
            TOKENS, INPUT_WIDTH
        )
        expert_ids = roles["selected_experts"]["values"].reshape(TOKENS, 8)
        projection = roles["gate_up_projection"]["values"].reshape(
            TOKENS, 8, INPUT_WIDTH
        )
        token_index = 0
        route_index = 0
        expert = int(expert_ids[token_index, route_index])
        packed_activation = quantize_q8_k(activation[token_index])
        activation_payload_sha256 = hashlib.sha256(packed_activation).hexdigest()
        blocks_per_row = INPUT_WIDTH // 256
        row_bytes = blocks_per_row * 98
        operator_result = []
        selected_payload_sha256 = None

        with tempfile.TemporaryDirectory(prefix="p1-246-iq3-xxs-") as temp:
            operator = build_operator(Path(temp))
            if all_rows:
                expert_bytes = row_bytes * INPUT_WIDTH
                expert_offset = (expert * INPUT_WIDTH) * row_bytes
                gguf.f.seek(tensor["start"] + expert_offset)
                expert_payload = gguf.f.read(expert_bytes)
                if len(expert_payload) != expert_bytes:
                    raise ValueError("truncated IQ3_XXS expert payload")
                selected_payload_sha256 = hashlib.sha256(expert_payload).hexdigest()
                expert_buffer = ctypes.create_string_buffer(expert_payload)
                view = TensorRange(
                    GGML_IQ3_XXS,
                    2,
                    (ctypes.c_uint64 * 2)(INPUT_WIDTH, INPUT_WIDTH),
                    expert_bytes,
                    0,
                    INPUT_WIDTH,
                    expert_bytes,
                    ctypes.cast(expert_buffer, ctypes.c_void_p),
                )
                actual = np.empty(INPUT_WIDTH, dtype=np.float32)
                status = operator.inkling_iq3_xxs_project_range(
                    ctypes.byref(view),
                    packed_activation,
                    blocks_per_row,
                    actual.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                if status != 0:
                    raise ValueError("IQ3_XXS bounded multirow API rejected valid expert")
                expected = projection[token_index, route_index]
                errors = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
                maximum_error = float(np.max(errors))
                if maximum_error > ATOL:
                    worst = int(np.argmax(errors))
                    raise AssertionError(
                        f"row {worst}: scalar {actual[worst]} differs from capture "
                        f"{expected[worst]} by {maximum_error} > {ATOL}"
                    )
                selected_rows = sorted(set(ROWS_TO_CHECK) | {int(np.argmax(errors))})
                operator_result = [
                    {
                        "output_row": row,
                        "scalar_output": float(actual[row]),
                        "upstream_output": float(expected[row]),
                        "absolute_error": float(errors[row]),
                    }
                    for row in selected_rows
                ]
            else:
                function = operator.inkling_iq3_xxs_q8_k_row_dot
                for output_row in ROWS_TO_CHECK:
                    row_offset = (expert * INPUT_WIDTH + output_row) * row_bytes
                    gguf.f.seek(tensor["start"] + row_offset)
                    weight_row = gguf.f.read(row_bytes)
                    if len(weight_row) != row_bytes:
                        raise ValueError("truncated IQ3_XXS row payload")
                    actual = ctypes.c_float()
                    status = function(
                        weight_row,
                        packed_activation,
                        blocks_per_row,
                        ctypes.byref(actual),
                    )
                    if status != 0:
                        raise ValueError("IQ3_XXS scalar row API rejected valid row")
                    expected = float(projection[token_index, route_index, output_row])
                    error = abs(float(actual.value) - expected)
                    if error > ATOL:
                        raise AssertionError(
                            f"row {output_row}: scalar {actual.value} differs from capture "
                            f"{expected} by {error} > {ATOL}"
                        )
                    operator_result.append(
                        {
                            "output_row": output_row,
                            "weight_row_sha256": hashlib.sha256(weight_row).hexdigest(),
                            "scalar_output": float(actual.value),
                            "upstream_output": expected,
                            "absolute_error": error,
                        }
                    )
        return {
            "task": "P1.247" if all_rows else "P1.246",
            "model_sha256": model_hash,
            "source_revision": SOURCE_REVISION,
            "trace_sha256": TRACE_SHA256,
            "state_slot": int(slot),
            "token_index": token_index,
            "route_index": route_index,
            "expert_id": expert,
            "input_width": INPUT_WIDTH,
            "activation_quantization": "validated Q8_K packer",
            "packed_activation_sha256": activation_payload_sha256,
            "selected_expert_payload_sha256": selected_payload_sha256,
            "projection_mode": "bounded full-row range" if all_rows else "selected scalar rows",
            "output_rows_validated": INPUT_WIDTH if all_rows else len(operator_result),
            "checked_rows": operator_result,
            "maximum_absolute_error": max(
                item["absolute_error"] for item in operator_result
            ),
            "tolerance": ATOL,
            "full_runtime_claim": False,
            "performance_claim": False,
            "gpu_claim": False,
        }
    finally:
        gguf.f.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--all-rows",
        action="store_true",
        help="validate all 2304 output rows through the bounded range API (P1.247)",
    )
    parser.add_argument(
        "--all-routes",
        action="store_true",
        help="validate all 64 token/expert routes through the indexed API (P1.248)",
    )
    parser.add_argument(
        "--all-visits",
        action="store_true",
        help="validate all three core visits when combined with --all-routes (P1.249)",
    )
    args = parser.parse_args()
    result = validate(
        args.model,
        args.trace,
        all_rows=args.all_rows,
        all_routes=args.all_routes,
        all_visits=args.all_visits,
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        "PASS actual IQ3_XXS gate/up rows match pinned upstream capture "
        f"(task {result['task']}, routes {result.get('route_count', result.get('total_outputs_validated', 1))}, "
        f"max error {result['maximum_absolute_error']:.3g})"
    )


if __name__ == "__main__":
    main()
