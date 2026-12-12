#!/usr/bin/env python3
"""Deterministic synthetic checks for the baseline IQ2_XXS x Q8_K runtime."""

from __future__ import annotations

import argparse
import ctypes
import struct
from pathlib import Path

import numpy as np
from ggml_q8_k import dequantize_q8_k, quantize_q8_k
from gguf_iq2_xxs import BLOCK_BYTES, decode_iq2_xxs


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


def configure(path: Path):
    lib = ctypes.CDLL(str(path))
    f32p = ctypes.POINTER(ctypes.c_float)
    lib.inkling_iq2_xxs_q8_k_row_dot.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        f32p,
    ]
    lib.inkling_iq2_xxs_q8_k_row_dot.restype = ctypes.c_int
    lib.inkling_iq2_xxs_project_range.argtypes = [
        ctypes.POINTER(TensorRange),
        ctypes.c_void_p,
        ctypes.c_uint64,
        f32p,
    ]
    lib.inkling_iq2_xxs_project_range.restype = ctypes.c_int
    lib.inkling_iq2_xxs_project_range_isa.argtypes = [
        ctypes.POINTER(TensorRange),
        ctypes.c_void_p,
        ctypes.c_uint64,
        f32p,
        ctypes.c_int,
    ]
    lib.inkling_iq2_xxs_project_range_isa.restype = ctypes.c_int
    lib.inkling_iq2_xxs_runtime_has_ssse3.restype = ctypes.c_int
    lib.inkling_iq2_xxs_q8_k_row_dot_isa.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        f32p,
        ctypes.c_int,
    ]
    lib.inkling_iq2_xxs_q8_k_row_dot_isa.restype = ctypes.c_int
    lib.inkling_iq2_xxs_quantize_q8_k.argtypes = [
        f32p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint64,
    ]
    lib.inkling_iq2_xxs_quantize_q8_k.restype = ctypes.c_int
    return lib


def random_weight(rng: np.random.Generator, blocks: int) -> bytes:
    data = bytearray(blocks * BLOCK_BYTES)
    for block in range(blocks):
        offset = block * BLOCK_BYTES
        struct.pack_into("<e", data, offset, float(rng.uniform(0.02, 0.4)))
        data[offset + 2 : offset + BLOCK_BYTES] = rng.integers(0, 256, 64, dtype=np.uint8).tobytes()
    return bytes(data)


def run(path: Path) -> dict:
    lib = configure(path)
    rng = np.random.default_rng(0x1A2FF5)
    checked = 0
    max_error = 0.0
    for blocks, rows in ((1, 1), (2, 3), (9, 5)):
        width = blocks * 256
        activation = rng.normal(0.0, 0.7, width).astype(np.float32)
        q8_ref = quantize_q8_k(activation)
        q8_project = ctypes.create_string_buffer(len(q8_ref))
        if lib.inkling_iq2_xxs_quantize_q8_k(
            activation.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            width,
            q8_project,
            len(q8_ref),
        ):
            raise RuntimeError("project Q8_K activation packing failed")
        if q8_project.raw != q8_ref:
            raise AssertionError(f"Q8_K packer mismatch at width {width}")
        payload = b"".join(random_weight(rng, blocks) for _ in range(rows))
        weight_buffer = ctypes.create_string_buffer(payload)
        q8_buffer = ctypes.create_string_buffer(q8_ref)
        decoded = decode_iq2_xxs(payload, (rows, width)).astype(np.float64)
        activation_ref = dequantize_q8_k(q8_ref, width).astype(np.float64)
        expected = (decoded @ activation_ref).astype(np.float32)
        actual = np.empty(rows, dtype=np.float32)
        view = TensorRange(
            16,
            2,
            (ctypes.c_uint64 * 2)(width, rows),
            len(payload),
            0,
            rows,
            len(payload),
            ctypes.addressof(weight_buffer),
        )
        if lib.inkling_iq2_xxs_project_range(
            ctypes.byref(view),
            q8_buffer,
            blocks,
            actual.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ):
            raise RuntimeError(f"project IQ2_XXS projection failed at width {width}")
        scalar = np.empty(rows, dtype=np.float32)
        if lib.inkling_iq2_xxs_project_range_isa(
            ctypes.byref(view),
            q8_buffer,
            blocks,
            scalar.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            1,
        ):
            raise RuntimeError("forced scalar projection failed")
        if lib.inkling_iq2_xxs_runtime_has_ssse3():
            ssse3 = np.empty(rows, dtype=np.float32)
            if lib.inkling_iq2_xxs_project_range_isa(
                ctypes.byref(view),
                q8_buffer,
                blocks,
                ssse3.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                2,
            ):
                raise RuntimeError("forced SSSE3 projection failed")
            if not np.array_equal(scalar.view(np.uint32), ssse3.view(np.uint32)):
                raise AssertionError(f"SSSE3/scalar bitwise mismatch at width {width}")
            if not np.array_equal(actual.view(np.uint32), ssse3.view(np.uint32)):
                raise AssertionError(f"automatic SSSE3 dispatch mismatch at width {width}")
        else:
            unsupported = np.empty(rows, dtype=np.float32)
            if (
                lib.inkling_iq2_xxs_project_range_isa(
                    ctypes.byref(view),
                    q8_buffer,
                    blocks,
                    unsupported.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    2,
                )
                == 0
            ):
                raise AssertionError("unsupported forced SSSE3 was accepted")
            if not np.array_equal(actual.view(np.uint32), scalar.view(np.uint32)):
                raise AssertionError("automatic scalar fallback mismatch")
        error = float(np.max(np.abs(actual - expected)))
        tolerance = max(2e-4, float(np.max(np.abs(expected))) * 2e-6)
        if error > tolerance:
            raise AssertionError(f"projection error {error} exceeds {tolerance} at width {width}")
        max_error = max(max_error, error)
        checked += rows
        invalid = TensorRange(
            16,
            2,
            (ctypes.c_uint64 * 2)(width + 1, rows),
            len(payload),
            0,
            rows,
            len(payload),
            ctypes.addressof(weight_buffer),
        )
        if (
            lib.inkling_iq2_xxs_project_range(
                ctypes.byref(invalid),
                q8_buffer,
                blocks,
                actual.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            == 0
        ):
            raise AssertionError("invalid unaligned IQ2_XXS input width was accepted")
    zero = np.zeros(256, dtype=np.float32)
    zero_packed = ctypes.create_string_buffer(292)
    if lib.inkling_iq2_xxs_quantize_q8_k(
        zero.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), zero.size, zero_packed, 292
    ) or zero_packed.raw != quantize_q8_k(zero):
        raise AssertionError("all-zero Q8_K input did not use the canonical encoding")
    invalid = zero.copy()
    invalid[17] = np.nan
    invalid_packed = ctypes.create_string_buffer(292)
    if (
        lib.inkling_iq2_xxs_quantize_q8_k(
            invalid.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            invalid.size,
            invalid_packed,
            292,
        )
        == 0
    ):
        raise AssertionError("non-finite Q8_K input was accepted")
    if lib.inkling_iq2_xxs_runtime_has_ssse3():
        blocks = 1
        weight = random_weight(rng, blocks)
        noncanonical = bytearray(quantize_q8_k(rng.normal(size=256).astype(np.float32)))
        noncanonical[4] = 0x80
        weight_buffer = ctypes.create_string_buffer(weight)
        q8_buffer = ctypes.create_string_buffer(bytes(noncanonical))
        results = []
        for isa in (1, 2):
            output = np.empty(1, dtype=np.float32)
            if lib.inkling_iq2_xxs_q8_k_row_dot_isa(
                weight_buffer,
                q8_buffer,
                blocks,
                output.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                isa,
            ):
                raise RuntimeError(f"noncanonical Q8_K row dot failed for ISA {isa}")
            results.append(output.view(np.uint32)[0])
        if results[0] != results[1]:
            raise AssertionError("SSSE3 fallback mishandled Q8_K code -128")
        view = TensorRange(
            16,
            2,
            (ctypes.c_uint64 * 2)(256, 1),
            len(weight),
            0,
            1,
            len(weight),
            ctypes.addressof(weight_buffer),
        )
        row_outputs = []
        for isa in (1, 2):
            output = np.empty(1, dtype=np.float32)
            if lib.inkling_iq2_xxs_project_range_isa(
                ctypes.byref(view),
                q8_buffer,
                1,
                output.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                isa,
            ):
                raise RuntimeError(f"noncanonical Q8_K projection failed for ISA {isa}")
            row_outputs.append(output.view(np.uint32)[0])
        if row_outputs[0] != row_outputs[1]:
            raise AssertionError("SSSE3 range fallback mishandled Q8_K code -128")
    return {
        "synthetic_shapes": [[256, 1], [512, 3], [2304, 5]],
        "rows_checked": checked,
        "q8_k_packer_matches_reference": True,
        "max_absolute_error_vs_decoded_f64": max_error,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.runtime)
    print(
        f"PASS IQ2_XXS x Q8_K synthetic runtime: {result['rows_checked']} rows; "
        f"max F64 error {result['max_absolute_error_vs_decoded_f64']:.7g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
