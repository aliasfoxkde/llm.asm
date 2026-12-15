"""Synthetic end-to-end test for IQ3_XXS indexed projection plus SITU."""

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


class IndexedTensor(ctypes.Structure):
    _fields_: ClassVar[list] = [
        ("ggml_type_id", ctypes.c_uint32),
        ("rank", ctypes.c_uint32),
        ("dimensions", ctypes.c_uint64 * 3),
        ("tensor_byte_size", ctypes.c_uint64),
        ("payload_byte_size", ctypes.c_uint64),
        ("weight_payload", ctypes.c_void_p),
    ]


class CompositionTests(unittest.TestCase):
    argtypes: list[Any]
    indexed: Any
    projection: Any
    restype: Any
    situ: Any
    tempdir: Any

    @classmethod
    def setUpClass(cls) -> None:
        cls.tempdir = tempfile.TemporaryDirectory(prefix="iq3-situ-composition-")
        library_dir = Path(cls.tempdir.name)
        common = [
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
        projection_path = library_dir / "libiq3.so"
        situ_path = library_dir / "libsitu.so"
        subprocess.run(
            [
                *common,
                str(ROOT / "shared/inkling_iq3_xxs_q8_k_runtime.c"),
                "-o",
                str(projection_path),
            ],
            check=True,
        )
        subprocess.run(
            [*common, str(ROOT / "shared/inkling_situ.c"), "-lm", "-o", str(situ_path)],
            check=True,
        )
        cls.projection = ctypes.CDLL(str(projection_path))
        cls.indexed = cls.projection.inkling_iq3_xxs_project_indexed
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
        cls.situ = ctypes.CDLL(str(situ_path)).inkling_situ_activate
        cls.situ.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ]
        cls.situ.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tempdir.cleanup()

    def test_indexed_projection_feeds_situ_in_token_route_order(self) -> None:
        rng = np.random.default_rng(252)
        input_width, output_width, experts = 256, 4, 2
        tokens, top_k = 2, 2
        weights = rng.integers(
            0,
            256,
            size=experts * output_width * BLOCK_BYTES,
            dtype=np.uint8,
        )
        weights[::BLOCK_BYTES] = 0
        weights[1::BLOCK_BYTES] = 0x3C
        activations = rng.normal(size=(tokens, input_width)).astype(np.float32)
        packed_tokens = b"".join(quantize_q8_k(row) for row in activations)
        ids = np.array([[0, 1], [1, 0]], dtype=np.int32)
        tensor = IndexedTensor(
            18,
            3,
            (ctypes.c_uint64 * 3)(input_width, output_width, experts),
            len(weights),
            len(weights),
            weights.ctypes.data,
        )
        projection = np.empty((tokens, top_k, output_width), dtype=np.float32)
        self.assertEqual(
            self.indexed(
                ctypes.byref(tensor),
                packed_tokens,
                len(packed_tokens),
                1,
                tokens,
                ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                top_k,
                projection.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                projection.size,
            ),
            0,
        )

        reference_projection = np.empty_like(projection)
        for token in range(tokens):
            activation = dequantize_q8_k(
                packed_tokens[token * 292 : (token + 1) * 292], input_width
            )
            for route in range(top_k):
                expert = int(ids[token, route])
                start = expert * output_width * BLOCK_BYTES
                payload = weights[start : start + output_width * BLOCK_BYTES].tobytes()
                decoded = decode_iq3_xxs(payload, (output_width, input_width))
                reference_projection[token, route] = (
                    decoded.astype(np.float64) @ activation
                ).astype(np.float32)
        np.testing.assert_allclose(projection, reference_projection, atol=0.01, rtol=2e-6)

        actual_situ = np.empty(tokens * top_k * 2, dtype=np.float32)
        self.assertEqual(
            self.situ(
                projection.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                tokens * top_k,
                2,
                4.0,
                25.0,
                actual_situ.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ),
            0,
        )
        merged = reference_projection.reshape(tokens * top_k, 4)
        gate, up = merged[:, :2], merged[:, 2:]
        with np.errstate(over="ignore"):
            expected_situ = (
                (4.0 * np.tanh(gate / 4.0) / (1.0 + np.exp(-gate))) * (25.0 * np.tanh(up / 25.0))
            ).reshape(-1)
        np.testing.assert_allclose(actual_situ, expected_situ, atol=0.02, rtol=2e-5)


if __name__ == "__main__":
    unittest.main()
