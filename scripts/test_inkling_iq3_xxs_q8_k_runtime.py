"""Test the baseline-safe IQ3_XXS x Q8_K scalar row operator."""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from ggml_q8_k import dequantize_q8_k, quantize_q8_k
from gguf_iq3_xxs import BLOCK_BYTES, decode_iq3_xxs

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "shared/inkling_iq3_xxs_q8_k_runtime.c"


class TensorRange(ctypes.Structure):
    _fields_: ClassVar[list] = [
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
    _fields_: ClassVar[list] = [
        ("ggml_type_id", ctypes.c_uint32),
        ("rank", ctypes.c_uint32),
        ("dimensions", ctypes.c_uint64 * 3),
        ("tensor_byte_size", ctypes.c_uint64),
        ("payload_byte_size", ctypes.c_uint64),
        ("weight_payload", ctypes.c_void_p),
    ]


class IQ3XXSQ8KRuntimeTests(unittest.TestCase):
    argtypes: list[Any]
    indexed: Any
    lib: Any
    project: Any
    restype: Any
    row_dot: Any
    tempdir: Any

    @classmethod
    def setUpClass(cls) -> None:
        cls.tempdir = tempfile.TemporaryDirectory(prefix="iq3-xxs-q8-k-")
        library = Path(cls.tempdir.name) / "libiq3_xxs_q8_k.so"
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
                "-shared",
                "-fPIC",
                str(SOURCE),
                "-o",
                str(library),
            ],
            check=True,
        )
        cls.lib = ctypes.CDLL(str(library))
        cls.row_dot = cls.lib.inkling_iq3_xxs_q8_k_row_dot
        cls.row_dot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float),
        ]
        cls.row_dot.restype = ctypes.c_int
        cls.project = cls.lib.inkling_iq3_xxs_project_range
        cls.project.argtypes = [
            ctypes.POINTER(TensorRange),
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float),
        ]
        cls.project.restype = ctypes.c_int
        cls.indexed = cls.lib.inkling_iq3_xxs_project_indexed
        cls.indexed.argtypes = [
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
        cls.indexed.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tempdir.cleanup()

    def test_random_multiblock_row_matches_decoded_reference(self) -> None:
        rng = np.random.default_rng(20261206)
        weight_bytes = rng.integers(0, 256, size=9 * BLOCK_BYTES, dtype=np.uint8)
        weight_bytes[::BLOCK_BYTES] = 0x00
        weight_bytes[1::BLOCK_BYTES] = 0x3C
        weight = weight_bytes.tobytes()
        activation = rng.normal(0, 0.7, size=9 * 256).astype(np.float32)
        packed_activation = quantize_q8_k(activation)
        result = ctypes.c_float()
        self.assertEqual(self.row_dot(weight, packed_activation, 9, ctypes.byref(result)), 0)

        decoded_weight = decode_iq3_xxs(weight, (9 * 256,))
        decoded_activation = dequantize_q8_k(packed_activation, 9 * 256)
        reference = float(np.dot(decoded_weight.astype(np.float64), decoded_activation))
        self.assertAlmostEqual(result.value, reference, delta=max(0.02, abs(reference) * 2e-6))

    def test_bounded_range_validates_shape_payload_and_selected_rows(self) -> None:
        rng = np.random.default_rng(245)
        width = 512
        rows = 3
        weights = rng.integers(0, 256, size=rows * (width // 256) * BLOCK_BYTES, dtype=np.uint8)
        weights[::BLOCK_BYTES] = 0x00
        weights[1::BLOCK_BYTES] = 0x3C
        activation = quantize_q8_k(rng.normal(size=width).astype(np.float32))
        view = TensorRange(
            18,
            2,
            (ctypes.c_uint64 * 2)(width, rows),
            len(weights),
            1,
            2,
            2 * (width // 256) * BLOCK_BYTES,
            weights.ctypes.data + (width // 256) * BLOCK_BYTES,
        )
        output = (ctypes.c_float * 2)()
        self.assertEqual(self.project(ctypes.byref(view), activation, 2, output), 0)

        row_bytes = (width // 256) * BLOCK_BYTES
        for index in range(2):
            decoded_weight = decode_iq3_xxs(
                weights[(index + 1) * row_bytes : (index + 2) * row_bytes].tobytes(),
                (width,),
            )
            dequantized = dequantize_q8_k(activation, width)
            reference = float(np.dot(decoded_weight.astype(np.float64), dequantized))
            self.assertAlmostEqual(output[index], reference, delta=max(0.01, abs(reference) * 2e-6))

        view.payload_byte_size -= 1
        self.assertNotEqual(self.project(ctypes.byref(view), activation, 2, output), 0)
        view.payload_byte_size += 1
        view.ggml_type_id = 14
        self.assertNotEqual(self.project(ctypes.byref(view), activation, 2, output), 0)

    def test_row_dot_rejects_invalid_arguments(self) -> None:
        result = ctypes.c_float()
        self.assertNotEqual(self.row_dot(None, b"x" * 292, 1, ctypes.byref(result)), 0)
        self.assertNotEqual(self.row_dot(b"x" * 98, b"x" * 292, 0, ctypes.byref(result)), 0)

    def test_indexed_projection_is_token_major_then_route_major(self) -> None:
        rng = np.random.default_rng(248)
        rows = 2
        experts = 2
        weights = rng.integers(0, 256, size=rows * experts * BLOCK_BYTES, dtype=np.uint8)
        weights[::BLOCK_BYTES] = 0
        weights[1::BLOCK_BYTES] = 0x3C
        activations = rng.normal(size=(2, 256)).astype(np.float32)
        packed = b"".join(quantize_q8_k(token) for token in activations)
        ids = np.array([[0, 1], [1, 0]], dtype=np.int32)
        view = IndexedTensor(
            18,
            3,
            (ctypes.c_uint64 * 3)(256, rows, experts),
            len(weights),
            len(weights),
            weights.ctypes.data,
        )
        output = np.empty((2, 2, rows), dtype=np.float32)
        self.assertEqual(
            self.indexed(
                ctypes.byref(view),
                packed,
                len(packed),
                1,
                2,
                ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                2,
                output.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                output.size,
            ),
            0,
        )
        for token in range(2):
            for route in range(2):
                expert = int(ids[token, route])
                first = (expert * rows) * BLOCK_BYTES
                weight_rows = weights[first : first + rows * BLOCK_BYTES]
                decoded = decode_iq3_xxs(weight_rows.tobytes(), (rows, 256))
                decoded_activation = dequantize_q8_k(packed[token * 292 : (token + 1) * 292], 256)
                expected = decoded.astype(np.float64) @ decoded_activation
                np.testing.assert_allclose(output[token, route], expected, rtol=2e-6, atol=0.01)
        ids[1, 1] = experts
        self.assertNotEqual(
            self.indexed(
                ctypes.byref(view),
                packed,
                len(packed),
                1,
                2,
                ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                2,
                output.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                output.size,
            ),
            0,
        )


if __name__ == "__main__":
    unittest.main()
