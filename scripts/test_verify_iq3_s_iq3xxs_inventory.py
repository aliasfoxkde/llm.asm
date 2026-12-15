#!/usr/bin/env python3
"""Tests bounded IQ3_S inventory streaming and HTTP range validation."""

from __future__ import annotations

import ctypes
import io
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from gguf_iq3_s import BLOCK_BYTES
from verify_iq3_s_iq3xxs_inventory import verify_inventory, verify_stream

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/reference/iq3_s_upstream_oracle.c"


class Response(io.BytesIO):
    def __init__(self, raw: bytes, status: int, content_range: str):
        super().__init__(raw)
        self.status = status
        self.headers = {"Content-Range": content_range}


class IQ3SInventoryTests(unittest.TestCase):
    argtypes: list[Any]
    oracle: Any
    restype: Any
    tempdir: Any

    @classmethod
    def setUpClass(cls):
        cls.tempdir = tempfile.TemporaryDirectory(prefix="iq3-s-inventory-tests-")
        library = Path(cls.tempdir.name) / "oracle.so"
        subprocess.run(
            ["gcc", "-O2", "-std=gnu11", "-shared", "-fPIC", str(SOURCE), "-o", str(library)],
            check=True,
        )
        cls.oracle = ctypes.CDLL(str(library)).ggml_iq3_s_dequantize_fixture
        cls.oracle.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
        cls.oracle.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls):
        cls.tempdir.cleanup()

    def test_stream_checks_chunks_and_exact_length(self):
        rng = np.random.default_rng(6103)
        raw = rng.integers(0, 256, 7 * BLOCK_BYTES, dtype=np.uint8).tobytes()
        tensor = {
            "name": "fixture.weight",
            "type_id": 21,
            "type_name": "IQ3_S",
            "shape": [7 * 256],
            "byte_size": len(raw),
            "offset": 12,
        }
        record = verify_stream(tensor, io.BytesIO(raw), self.oracle, chunk_blocks=3)
        self.assertEqual(record["blocks"], 7)
        self.assertTrue(record["python_c_bitwise_equal"])

    def test_stream_rejects_type_shape_length_and_truncation(self):
        raw = bytes(BLOCK_BYTES)
        tensor = {
            "name": "x",
            "type_id": 21,
            "type_name": "IQ3_S",
            "shape": [256],
            "byte_size": BLOCK_BYTES,
            "offset": 0,
        }
        for updates, payload, message in (
            ({"type_id": 20}, raw, "type ID 21"),
            ({"shape": [255]}, raw, "divisible by 256"),
            ({"byte_size": 109}, raw, "byte size disagrees"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                verify_stream(tensor | updates, io.BytesIO(payload), self.oracle)
        with self.assertRaisesRegex(ValueError, "truncated ranged"):
            verify_stream(tensor, io.BytesIO(raw[:-1]), self.oracle)
        with self.assertRaisesRegex(ValueError, "exceeds payload"):
            verify_stream(tensor, io.BytesIO(raw + b"x"), self.oracle)

    def test_inventory_uses_exact_ranges_and_rejects_bad_content_range(self):
        names = sorted(("blk.9.ffn_gate_up_exps.weight",))
        payloads = {name: bytes([index]) * BLOCK_BYTES for index, name in enumerate(names)}
        tensors: list[dict[str, object]] = []
        start = 100
        for name in names:
            tensors.append(
                {
                    "name": name,
                    "shape": [256],
                    "type_id": 21,
                    "type_name": "IQ3_S",
                    "offset": start,
                    "data_offset_relative": start,
                    "byte_size": BLOCK_BYTES,
                }
            )
            start += BLOCK_BYTES
        inventory = {
            "file": "Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf",
            "file_size": 10608205952,
            "data_offset": 0,
            "revision": "f0da1097633dd7c2f5733e4077cff861be122245",
            "artifact_sha256_pinned_not_recomputed": "f6533d05a0f01d6187160a51dc43e136b39dcc69485c2b819fda7ade0f4611ea",
            "tensors": tensors,
        }
        payload_by_range: dict[str, bytes] = {}
        for tensor in tensors:
            first = int(str(tensor["offset"]))
            payload_by_range[f"bytes={first}-{first + BLOCK_BYTES - 1}"] = payloads[
                str(tensor["name"])
            ]

        def opener(request, timeout):
            requested = request.headers["Range"]
            key = requested
            body = payload_by_range[key]
            start_byte, end_byte = map(int, requested.removeprefix("bytes=").split("-"))
            return Response(body, 206, f"bytes {start_byte}-{end_byte}/10608205952")

        result = verify_inventory(inventory, opener=opener, progress=lambda _: None, chunk_blocks=1)
        self.assertEqual(result["tensor_count"], 1)
        self.assertEqual(result["total_payload_bytes"], BLOCK_BYTES)
        self.assertTrue(result["all_python_c_bitwise_equal"])

        def bad_opener(request, timeout):
            return Response(
                payload_by_range[request.headers["Range"]], 206, "bytes 0-109/10608205952"
            )

        with self.assertRaisesRegex(ValueError, "unexpected Content-Range"):
            verify_inventory(inventory, opener=bad_opener, progress=lambda _: None, chunk_blocks=1)


if __name__ == "__main__":
    unittest.main()
