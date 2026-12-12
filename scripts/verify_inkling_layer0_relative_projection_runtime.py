#!/usr/bin/env python3
"""Validate baseline assembly BF16 projection against C and the pinned fixture."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
CAPTURE_SHA256 = "421456993055106ce4f9f0053be466152d87119c13911e9c87509fae18600713"
WEIGHT_SHA256 = "045ca8a488127a282aaec4b1d92213a8d3e2b2f9a9699896c39dfb453fc4622e"
CLIP_SHA256 = "cb6821d41d271b25d517209e12934c8291f1435555bc00c35681ecc231ab7ce9"
PROJECTION_TOLERANCE = 2e-4
CLIP_TOLERANCE = 5e-5


class TensorRange(ctypes.Structure):
    _fields_ = [
        ("ggml_type_id", ctypes.c_uint32),
        ("rank", ctypes.c_uint32),
        ("dimensions", ctypes.c_uint64 * 2),
        ("tensor_byte_size", ctypes.c_uint64),
        ("first_row", ctypes.c_uint64),
        ("row_count", ctypes.c_uint64),
        ("payload_byte_size", ctypes.c_uint64),
        ("row_payload", ctypes.POINTER(ctypes.c_uint16)),
    ]


def float_values(record: dict[str, str]) -> np.ndarray:
    return np.fromiter(
        (float.fromhex(value) for value in record["values_hex"].split(",")), dtype=np.float32
    )


def validate_sse2_tail_widths(default_api, sse2_api, grouped_oracle) -> list[int]:
    widths = [1, 2, 3, 4, 5, 7, 8, 9]
    for width in widths:
        rows = 3
        weight_values = np.resize(
            np.asarray([0x3F80, 0xBF80, 0x4000, 0x0080, 0x4040, 0x0001], dtype=np.uint16),
            rows * width,
        )
        activation = np.resize(
            np.asarray(
                [
                    1.00390625,
                    -2.0078125,
                    0.33325195,
                    -0.125,
                    3.5,
                    0.0000612736,
                    -0.75,
                    5.25,
                    -1.125,
                ],
                dtype=np.float32,
            ),
            width,
        )
        storage = (ctypes.c_uint16 * (rows * width)).from_buffer_copy(weight_values.tobytes())
        pointer = ctypes.cast(storage, ctypes.POINTER(ctypes.c_uint16))
        descriptor = TensorRange(
            30,
            2,
            (ctypes.c_uint64 * 2)(width, rows),
            rows * width * 2,
            0,
            rows,
            rows * width * 2,
            pointer,
        )
        actual = np.empty(rows, dtype=np.float32)
        default = np.empty(rows, dtype=np.float32)
        expected = np.empty(rows, dtype=np.float32)
        activation_ptr = activation.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        if (
            default_api(
                ctypes.byref(descriptor),
                activation_ptr,
                width,
                default.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            != 0
        ):
            raise AssertionError(f"default projection rejected width {width}")
        if (
            sse2_api(
                ctypes.byref(descriptor),
                activation_ptr,
                width,
                actual.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            != 0
        ):
            raise AssertionError(f"SSE2 tail projection rejected width {width}")
        if (
            grouped_oracle(
                pointer,
                activation_ptr,
                width,
                rows,
                expected.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            != 0
        ):
            raise AssertionError(f"grouped C oracle rejected width {width}")
        if (
            not np.isfinite(actual).all()
            or not np.isfinite(default).all()
            or not np.isfinite(expected).all()
            or not np.array_equal(actual, expected)
            or not np.array_equal(default, actual)
        ):
            raise AssertionError(f"SSE2/C tail parity failed at width {width}")
    return widths


def validate_batch4_tail_widths(batch4_api, grouped_oracle) -> list[int]:
    widths = [1, 2, 3, 4, 5, 7, 8, 9]
    pattern = np.asarray(
        [1.00390625, -2.0078125, 0.33325195, -0.125, 3.5, 0.0000612736, -0.75, 5.25, -1.125],
        dtype=np.float32,
    )
    for width in widths:
        rows = 3
        weight_values = np.resize(
            np.asarray([0x3F80, 0xBF80, 0x4000, 0x0080, 0x4040, 0x0001], dtype=np.uint16),
            rows * width,
        )
        activations = np.resize(pattern, 4 * width).reshape(4, width)
        storage = (ctypes.c_uint16 * (rows * width)).from_buffer_copy(weight_values.tobytes())
        matrix = ctypes.cast(storage, ctypes.POINTER(ctypes.c_uint16))
        descriptor = TensorRange(
            30,
            2,
            (ctypes.c_uint64 * 2)(width, rows),
            rows * width * 2,
            0,
            rows,
            rows * width * 2,
            matrix,
        )
        guarded = np.full(4 * rows + 2, np.float32(123.0), dtype=np.float32)
        output = guarded.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        if (
            batch4_api(
                ctypes.byref(descriptor),
                activations.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                width,
                output,
            )
            != 0
        ):
            raise AssertionError(f"four-token SSE2 batch rejected width {width}")
        for token in range(4):
            expected = np.empty(rows, dtype=np.float32)
            activation = activations[token].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if (
                grouped_oracle(
                    matrix,
                    activation,
                    width,
                    rows,
                    expected.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                != 0
            ):
                raise AssertionError(f"grouped oracle rejected batch tail width {width}")
            start = token * rows
            if not np.array_equal(guarded[start : start + rows], expected):
                raise AssertionError(f"four-token SSE2/C tail parity failed at width {width}")
        if not np.all(guarded[-2:] == np.float32(123.0)):
            raise AssertionError(f"four-token SSE2 batch overwrote guards at width {width}")
    return widths


def validate_batch8_tail_widths(batch8_api, grouped_oracle) -> list[int]:
    widths = [1, 2, 3, 4, 5, 7, 8, 9]
    pattern = np.asarray(
        [1.00390625, -2.0078125, 0.33325195, -0.125, 3.5, 0.0000612736, -0.75, 5.25, -1.125],
        dtype=np.float32,
    )
    for width in widths:
        rows = 3
        weight_values = np.resize(
            np.asarray([0x3F80, 0xBF80, 0x4000, 0x0080, 0x4040, 0x0001], dtype=np.uint16),
            rows * width,
        )
        activations = np.resize(pattern, 8 * width).reshape(8, width)
        storage = (ctypes.c_uint16 * (rows * width)).from_buffer_copy(weight_values.tobytes())
        matrix = ctypes.cast(storage, ctypes.POINTER(ctypes.c_uint16))
        descriptor = TensorRange(
            30,
            2,
            (ctypes.c_uint64 * 2)(width, rows),
            rows * width * 2,
            0,
            rows,
            rows * width * 2,
            matrix,
        )
        guarded = np.full(8 * rows + 2, np.float32(123.0), dtype=np.float32)
        if (
            batch8_api(
                ctypes.byref(descriptor),
                activations.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                width,
                guarded.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            != 0
        ):
            raise AssertionError(f"eight-token SSE2 batch rejected width {width}")
        for token in range(8):
            expected = np.empty(rows, dtype=np.float32)
            activation = activations[token].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if (
                grouped_oracle(
                    matrix,
                    activation,
                    width,
                    rows,
                    expected.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                != 0
            ):
                raise AssertionError(f"grouped oracle rejected batch8 tail width {width}")
            start = token * rows
            if not np.array_equal(guarded[start : start + rows], expected):
                raise AssertionError(f"eight-token SSE2/C tail parity failed at width {width}")
        if not np.all(guarded[-2:] == np.float32(123.0)):
            raise AssertionError(f"eight-token SSE2 batch overwrote guards at width {width}")
    return widths


def check_invalid_contract(api, descriptor: TensorRange, activation, output) -> None:
    pointer = ctypes.POINTER(ctypes.c_float)
    if api(None, activation.ctypes.data_as(pointer), 2304, output.ctypes.data_as(pointer)) != 1:
        raise AssertionError("null BF16 tensor view was accepted")
    if (
        api(
            ctypes.byref(descriptor),
            activation.ctypes.data_as(pointer),
            2303,
            output.ctypes.data_as(pointer),
        )
        != 1
    ):
        raise AssertionError("activation width mismatch was accepted")
    invalid = TensorRange.from_buffer_copy(descriptor)
    invalid.ggml_type_id = 0
    if (
        api(
            ctypes.byref(invalid),
            activation.ctypes.data_as(pointer),
            2304,
            output.ctypes.data_as(pointer),
        )
        != 1
    ):
        raise AssertionError("wrong tensor type was accepted")
    invalid = TensorRange.from_buffer_copy(descriptor)
    invalid.payload_byte_size -= 1
    if (
        api(
            ctypes.byref(invalid),
            activation.ctypes.data_as(pointer),
            2304,
            output.ctypes.data_as(pointer),
        )
        != 1
    ):
        raise AssertionError("short tensor range was accepted")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--weight-payload", type=Path, required=True)
    parser.add_argument("--clip-payload", type=Path, required=True)
    parser.add_argument("--payload-manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", default="P1.343")
    args = parser.parse_args()

    weight = args.weight_payload.read_bytes()
    clip_payload = args.clip_payload.read_bytes()
    manifest = json.loads(args.payload_manifest.read_text())
    if manifest.get("model_sha256") != MODEL_SHA256:
        raise ValueError("payload manifest differs from the pinned model")
    for name, payload, expected in (
        ("blk.0.attn_rel.weight", weight, WEIGHT_SHA256),
        ("blk.0.attn_rel_clip.weight", clip_payload, CLIP_SHA256),
    ):
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"pinned tensor bytes differ for {name}")
    if len(weight) != 2304 * 384 * 2 or len(clip_payload) != 16 * 24 * 4:
        raise ValueError("pinned BF16 weight or clip scale size differs")
    if hashlib.sha256(args.capture.read_bytes()).hexdigest() != CAPTURE_SHA256:
        raise ValueError("P1.341 capture hash differs")

    from verify_inkling_layer0_relative_projection_capture import parse as parse_capture

    _, records = parse_capture(args.capture)
    activations = float_values(records["relative_projection_input"]).reshape(8, 2304)
    upstream = float_values(records["relative_projection_output"]).reshape(8, 384)
    callback = float_values(records["rcur_output"]).reshape(8, 24, 16)

    matrix_storage = (ctypes.c_uint16 * (2304 * 384)).from_buffer_copy(weight)
    matrix_pointer = ctypes.cast(matrix_storage, ctypes.POINTER(ctypes.c_uint16))
    library = ctypes.CDLL(str(args.runtime))
    api = library.inkling_bf16_project_range
    api.argtypes = [
        ctypes.POINTER(TensorRange),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
    ]
    api.restype = ctypes.c_int
    scalar_api = library.inkling_bf16_project_range_scalar
    scalar_api.argtypes = api.argtypes
    scalar_api.restype = ctypes.c_int
    sse2_api = library.inkling_bf16_project_range_sse2
    sse2_api.argtypes = api.argtypes
    sse2_api.restype = ctypes.c_int
    batch4_api = library.inkling_bf16_project_batch4_sse2
    batch4_api.argtypes = [
        ctypes.POINTER(TensorRange),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
    ]
    batch4_api.restype = ctypes.c_int
    batch8_api = library.inkling_bf16_project_batch8_sse2
    batch8_api.argtypes = batch4_api.argtypes
    batch8_api.restype = ctypes.c_int
    variable_api = library.inkling_bf16_project_batch_sse2
    variable_api.argtypes = [
        ctypes.POINTER(TensorRange),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
    ]
    variable_api.restype = ctypes.c_int
    oracle = library.bf16_f32_project_range_oracle
    oracle.argtypes = [
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
    ]
    oracle.restype = ctypes.c_int
    grouped_oracle = library.bf16_f32_project_range_grouped_oracle
    grouped_oracle.argtypes = oracle.argtypes
    grouped_oracle.restype = ctypes.c_int

    tail_widths = validate_sse2_tail_widths(api, sse2_api, grouped_oracle)
    batch4_tail_widths = validate_batch4_tail_widths(batch4_api, grouped_oracle)
    batch8_tail_widths = validate_batch8_tail_widths(batch8_api, grouped_oracle)
    row_bytes = 2304 * 2
    descriptor = TensorRange(
        30, 2, (ctypes.c_uint64 * 2)(2304, 384), len(weight), 0, 384, len(weight), matrix_pointer
    )
    assembly_rows: list[np.ndarray] = []
    default_rows: list[np.ndarray] = []
    sse2_rows: list[np.ndarray] = []
    batch4_rows: list[np.ndarray] = []
    for token in range(8):
        activation = np.ascontiguousarray(activations[token], dtype=np.float32)
        activation_pointer = activation.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        assembly = np.full(384, np.nan, dtype=np.float32)
        default = np.full(384, np.nan, dtype=np.float32)
        scalar_reference = np.full(384, np.nan, dtype=np.float32)
        vector = np.full(384, np.nan, dtype=np.float32)
        vector_reference = np.full(384, np.nan, dtype=np.float32)
        if (
            scalar_api(
                ctypes.byref(descriptor),
                activation_pointer,
                2304,
                assembly.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            != 0
        ):
            raise AssertionError(f"scalar assembly projection rejected token {token}")
        if (
            api(
                ctypes.byref(descriptor),
                activation_pointer,
                2304,
                default.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            != 0
        ):
            raise AssertionError(f"default projection rejected token {token}")
        if (
            sse2_api(
                ctypes.byref(descriptor),
                activation_pointer,
                2304,
                vector.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            != 0
        ):
            raise AssertionError(f"SSE2 assembly projection rejected token {token}")
        if (
            oracle(
                matrix_pointer,
                activation_pointer,
                2304,
                384,
                scalar_reference.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            != 0
        ):
            raise AssertionError(f"scalar C oracle rejected token {token}")
        if (
            grouped_oracle(
                matrix_pointer,
                activation_pointer,
                2304,
                384,
                vector_reference.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            != 0
        ):
            raise AssertionError(f"grouped C oracle rejected token {token}")
        if not all(
            np.isfinite(output).all()
            for output in (assembly, default, vector, scalar_reference, vector_reference)
        ):
            raise AssertionError(f"BF16 projection produced non-finite output for token {token}")
        if not np.array_equal(assembly, scalar_reference):
            raise AssertionError(f"scalar assembly and C projection differ at token {token}")
        if not np.array_equal(vector, vector_reference):
            raise AssertionError(f"SSE2 assembly and grouped C projection differ at token {token}")
        if not np.array_equal(default, vector):
            raise AssertionError(f"default projection differs from SSE2 at token {token}")
        if np.any(np.abs(assembly - upstream[token]) > PROJECTION_TOLERANCE) or np.any(
            np.abs(default - upstream[token]) > PROJECTION_TOLERANCE
        ):
            raise AssertionError(f"assembly projection differs from upstream at token {token}")
        assembly_rows.append(assembly)
        default_rows.append(default)
        sse2_rows.append(vector)

    for first_token in (0, 4):
        token_block = np.ascontiguousarray(
            activations[first_token : first_token + 4], dtype=np.float32
        )
        batch_output = np.full(4 * 384, np.nan, dtype=np.float32)
        if (
            batch4_api(
                ctypes.byref(descriptor),
                token_block.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                2304,
                batch_output.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            != 0
        ):
            raise AssertionError(f"four-token projection rejected block starting at {first_token}")
        block = batch_output.reshape(4, 384)
        if not np.isfinite(block).all() or not np.array_equal(
            block, np.stack(default_rows[first_token : first_token + 4])
        ):
            raise AssertionError(
                f"four-token projection differs from the default path at {first_token}"
            )
        for offset, token in enumerate(range(first_token, first_token + 4)):
            reference = np.empty(384, dtype=np.float32)
            activation_pointer = token_block[offset].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if grouped_oracle(
                matrix_pointer,
                activation_pointer,
                2304,
                384,
                reference.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ) != 0 or not np.array_equal(block[offset], reference):
                raise AssertionError(f"four-token SSE2/grouped-C parity failed at token {token}")
            batch4_rows.append(block[offset])

    batch8_output = np.full(8 * 384, np.nan, dtype=np.float32)
    if (
        batch8_api(
            ctypes.byref(descriptor),
            np.ascontiguousarray(activations).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            2304,
            batch8_output.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        != 0
    ):
        raise AssertionError("eight-token projection rejected the captured fixture")
    batch8_matrix = batch8_output.reshape(8, 384)
    if not np.isfinite(batch8_matrix).all() or not np.array_equal(
        batch8_matrix, np.stack(default_rows)
    ):
        raise AssertionError("eight-token projection differs from two batch4/default calls")
    for token in range(8):
        reference = np.empty(384, dtype=np.float32)
        activation_pointer = np.ascontiguousarray(activations[token]).ctypes.data_as(
            ctypes.POINTER(ctypes.c_float)
        )
        if grouped_oracle(
            matrix_pointer,
            activation_pointer,
            2304,
            384,
            reference.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ) != 0 or not np.array_equal(batch8_matrix[token], reference):
            raise AssertionError(f"eight-token SSE2/grouped-C parity failed at token {token}")

    variable_activations = np.tile(activations, (3, 1))[:17]
    variable_expected = np.tile(np.stack(default_rows), (3, 1))[:17]
    variable_counts = list(range(1, 18))
    for token_count in variable_counts:
        guarded = np.full(token_count * 384 + 2, np.float32(123.0), dtype=np.float32)
        if (
            variable_api(
                ctypes.byref(descriptor),
                np.ascontiguousarray(variable_activations[:token_count]).ctypes.data_as(
                    ctypes.POINTER(ctypes.c_float)
                ),
                2304,
                token_count,
                guarded.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            != 0
        ):
            raise AssertionError(f"variable-token projection rejected count {token_count}")
        if not np.array_equal(
            guarded[: token_count * 384], variable_expected[:token_count].reshape(-1)
        ) or not np.all(guarded[-2:] == np.float32(123.0)):
            raise AssertionError(
                f"variable-token projection mismatch or guard overwrite at {token_count}"
            )
    valid_activation = np.ascontiguousarray(activations[0])
    valid_activation_pointer = valid_activation.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    if (
        variable_api(
            ctypes.byref(descriptor),
            valid_activation_pointer,
            2304,
            0,
            np.empty(384, dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        != 1
    ):
        raise AssertionError("zero-token projection was accepted")
    if (
        variable_api(
            ctypes.byref(descriptor),
            valid_activation_pointer,
            2304,
            np.iinfo(np.uint64).max,
            np.empty(384, dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        != 1
    ):
        raise AssertionError("overflowing token count was accepted")

    scales = np.frombuffer(clip_payload, dtype="<f4").reshape(24, 16)
    source_clip = callback.reshape(8, 24, 16)
    clipped = []
    for rows in default_rows:
        scaled = np.asarray(rows.reshape(24, 16) * scales, dtype=np.float32)
        norms = np.sqrt(np.sum(scaled.astype(np.float64) ** 2, axis=1, dtype=np.float64)).astype(
            np.float32
        )
        denoms = np.maximum(norms, np.float32(8.0))
        reciprocal = np.asarray(np.float32(1.0) / denoms, dtype=np.float32)
        normalized = np.asarray(scaled * reciprocal[:, None], dtype=np.float32)
        clipped.append(np.asarray(normalized * np.float32(8.0), dtype=np.float32))
    clipped_array = np.stack(clipped)
    clip_error = np.abs(clipped_array - source_clip)
    if np.any(clip_error > CLIP_TOLERANCE):
        raise AssertionError(
            f"assembly output clipping differs from capture: {float(clip_error.max())}"
        )

    check_invalid_contract(
        api, descriptor, np.ascontiguousarray(activations[0]), np.empty(384, dtype=np.float32)
    )
    check_invalid_contract(
        scalar_api,
        descriptor,
        np.ascontiguousarray(activations[0]),
        np.empty(384, dtype=np.float32),
    )
    check_invalid_contract(
        sse2_api, descriptor, np.ascontiguousarray(activations[0]), np.empty(384, dtype=np.float32)
    )
    check_invalid_contract(
        batch4_api,
        descriptor,
        np.ascontiguousarray(activations[:4]),
        np.empty(4 * 384, dtype=np.float32),
    )
    check_invalid_contract(
        batch8_api,
        descriptor,
        np.ascontiguousarray(activations),
        np.empty(8 * 384, dtype=np.float32),
    )
    row_start, row_count = 19, 7
    ranged = TensorRange(
        30,
        2,
        (ctypes.c_uint64 * 2)(2304, 384),
        len(weight),
        row_start,
        row_count,
        row_count * row_bytes,
        ctypes.cast(
            ctypes.byref(matrix_storage, row_start * row_bytes), ctypes.POINTER(ctypes.c_uint16)
        ),
    )
    range_output = np.full(10, np.float32(123.0), dtype=np.float32)
    range_pointer = range_output.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    activation = np.ascontiguousarray(activations[-1], dtype=np.float32)
    if (
        scalar_api(
            ctypes.byref(ranged),
            activation.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            2304,
            range_pointer,
        )
        != 0
    ):
        raise AssertionError("valid scalar bounded BF16 row range was rejected")
    if not np.array_equal(
        range_output[:row_count], assembly_rows[-1][row_start : row_start + row_count]
    ) or not np.all(range_output[row_count:] == np.float32(123.0)):
        raise AssertionError("scalar bounded BF16 row-range output or guard values differ")
    range_output.fill(np.float32(123.0))
    if (
        sse2_api(
            ctypes.byref(ranged),
            activation.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            2304,
            range_pointer,
        )
        != 0
    ):
        raise AssertionError("valid SSE2 bounded BF16 row range was rejected")
    if not np.array_equal(
        range_output[:row_count], sse2_rows[-1][row_start : row_start + row_count]
    ) or not np.all(range_output[row_count:] == np.float32(123.0)):
        raise AssertionError("SSE2 bounded BF16 row-range output or guard values differ")
    range_output.fill(np.float32(123.0))
    if (
        api(
            ctypes.byref(ranged),
            activation.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            2304,
            range_pointer,
        )
        != 0
    ):
        raise AssertionError("valid default bounded BF16 row range was rejected")
    if not np.array_equal(
        range_output[:row_count], sse2_rows[-1][row_start : row_start + row_count]
    ) or not np.all(range_output[row_count:] == np.float32(123.0)):
        raise AssertionError("default bounded BF16 row-range output or guard values differ")

    result = {
        "task": args.task,
        "model_sha256": MODEL_SHA256,
        "weight_payload_sha256": hashlib.sha256(weight).hexdigest(),
        "capture_sha256": CAPTURE_SHA256,
        "projection_values": 8 * 384,
        "assembly_c_mismatches": 0,
        "default_api_uses_sse2": True,
        "default_vs_sse2_mismatches": 0,
        "sse2_grouped_c_mismatches": 0,
        "assembly_upstream_max_absolute_error": float(
            np.max(np.abs(np.stack(assembly_rows) - upstream))
        ),
        "sse2_upstream_max_absolute_error": float(np.max(np.abs(np.stack(sse2_rows) - upstream))),
        "projection_tolerance": PROJECTION_TOLERANCE,
        "clipped_values": 8 * 24 * 16,
        "clipping_max_absolute_error": float(clip_error.max()),
        "clip_tolerance": CLIP_TOLERANCE,
        "bounded_row_range_and_guard_passed": True,
        "invalid_contract_cases_passed": True,
        "sse2_tail_widths_validated": tail_widths,
        "batch4_tail_widths_validated": batch4_tail_widths,
        "batch8_tail_widths_validated": batch8_tail_widths,
        "batch4_grouped_c_mismatches": 0,
        "batch8_grouped_c_mismatches": 0,
        "variable_batch_token_counts_validated": variable_counts,
        "variable_batch_exact_mismatches": 0,
        "default_api_callback_validated": True,
        "full_runtime_or_performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS {args.task} BF16 assembly scalar/SSE2: {result['projection_values']} values, exact C parity, "
        f"upstream max errors {result['assembly_upstream_max_absolute_error']:.7g}/"
        f"{result['sse2_upstream_max_absolute_error']:.7g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
