#!/usr/bin/env python3
"""Tests bounded IQ4_XS streaming and strict range checks."""

from __future__ import annotations

import ctypes
import io
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
from gguf_iq4_xs import BLOCK_BYTES
from verify_actual_iq4_xs_iq3s_inventory import (
    ARTIFACT_FILE,
    ARTIFACT_SHA256,
    ARTIFACT_SIZE,
    EXPECTED,
    verify_inventory,
    verify_stream,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/reference/iq4_xs_upstream_oracle.c"


class Resp(io.BytesIO):
    def __init__(self, b, status, cr):
        super().__init__(b)
        self.status = status
        self.headers = {"Content-Range": cr}


class IQ4XSIQ3SInventoryTests(unittest.TestCase):
    argtypes: list[Any]
    oracle: Any
    tmp: Any

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        so = Path(cls.tmp.name) / "o.so"
        subprocess.run(
            ["gcc", "-O2", "-std=c11", "-shared", "-fPIC", str(SOURCE), "-o", str(so)], check=True
        )
        cls.oracle = ctypes.CDLL(str(so)).ggml_iq4_xs_dequantize_fixture
        cls.oracle.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_stream_parity_and_rejects_bad_input(self):
        rng = np.random.default_rng(711)
        raw = bytearray(rng.integers(0, 256, 5 * BLOCK_BYTES, dtype=np.uint8).tobytes())
        [
            raw.__setitem__(slice(i * BLOCK_BYTES, i * BLOCK_BYTES + 2), b"\x00\x3c")
            for i in range(5)
        ]
        raw_bytes = bytes(raw)
        t = {
            "name": "x",
            "shape": [1280],
            "type_id": 23,
            "type_name": "IQ4_XS",
            "byte_size": len(raw),
            "offset": 100,
        }
        self.assertTrue(
            verify_stream(t, io.BytesIO(raw_bytes), self.oracle, chunk_blocks=2)[
                "python_c_bitwise_equal"
            ]
        )
        for updates, msg in (
            ({"type_id": 16}, "type ID 23"),
            ({"shape": [255]}, "divisible by 256"),
            ({"byte_size": 1}, "byte size disagrees"),
        ):
            with self.assertRaisesRegex(ValueError, msg):
                verify_stream(t | updates, io.BytesIO(raw_bytes), self.oracle)
        with self.assertRaisesRegex(ValueError, "truncated tensor stream"):
            verify_stream(t, io.BytesIO(raw_bytes[:-1]), self.oracle)
        with self.assertRaisesRegex(ValueError, "excess bytes"):
            verify_stream(t, io.BytesIO(raw_bytes + b"x"), self.oracle)

    def test_inventory_ranges_and_artifact_identity(self):
        tensors = []
        bodies = {}
        names = sorted(EXPECTED)
        for i, n in enumerate(names):
            start = 200 + i * BLOCK_BYTES
            tensors.append(
                {
                    "name": n,
                    "shape": [256],
                    "type_id": 23,
                    "type_name": "IQ4_XS",
                    "offset": start,
                    "data_offset_relative": start - 100,
                    "byte_size": BLOCK_BYTES,
                }
            )
            bodies[f"bytes={start}-{start + BLOCK_BYTES - 1}"] = bytes([i]) * BLOCK_BYTES
        inv = {
            "file": ARTIFACT_FILE,
            "file_size": ARTIFACT_SIZE,
            "artifact_sha256_pinned_not_recomputed": ARTIFACT_SHA256,
            "data_offset": 100,
            "tensors": tensors,
        }

        def opener(q, timeout):
            a, b = map(int, q.headers["Range"].removeprefix("bytes=").split("-"))
            return Resp(bodies[q.headers["Range"]], 206, f"bytes {a}-{b}/{ARTIFACT_SIZE}")

        with patch("verify_actual_iq4_xs_iq3s_inventory.EXPECTED", set(names)):
            result = verify_inventory(inv, opener=opener, progress=lambda _: None, chunk_blocks=1)
            self.assertEqual(result["tensor_count"], 10)

            def bad(q, timeout):
                return Resp(bodies[q.headers["Range"]], 206, "bytes 0-65/10608205952")

            with self.assertRaisesRegex(ValueError, "unexpected Content-Range"):
                verify_inventory(inv, opener=bad, progress=lambda _: None, chunk_blocks=1)


if __name__ == "__main__":
    unittest.main()
