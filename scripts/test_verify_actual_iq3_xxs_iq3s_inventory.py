#!/usr/bin/env python3
"""Tests bounded IQ3_XXS tensor streaming and HTTP range validation."""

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
import verify_actual_iq3_xxs_iq3s_inventory as verify
from gguf_iq3_xxs import BLOCK_BYTES

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/reference/iq3_xxs_upstream_oracle.c"


class Response(io.BytesIO):
    def __init__(self, raw, status, content_range):
        super().__init__(raw)
        self.status = status
        self.headers = {"Content-Range": content_range}


class IQ3XXSIQ3SInventoryTests(unittest.TestCase):
    argtypes: list[Any]
    oracle: Any
    restype: Any
    tmp: Any

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="iq3-xxs-inventory-tests-")
        so = Path(cls.tmp.name) / "oracle.so"
        subprocess.run(
            ["gcc", "-O2", "-std=c11", "-shared", "-fPIC", str(SOURCE), "-o", str(so)], check=True
        )
        cls.oracle = ctypes.CDLL(str(so)).ggml_iq3_xxs_dequantize_fixture
        cls.oracle.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
        cls.oracle.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_stream_checks_chunks_and_exact_length(self):
        rng = np.random.default_rng(6104)
        raw = rng.integers(0, 256, 7 * BLOCK_BYTES, dtype=np.uint8).tobytes()
        tensor = {
            "name": "fixture.weight",
            "type_id": 18,
            "type_name": "IQ3_XXS",
            "shape": [7 * 256],
            "byte_size": len(raw),
            "offset": 12,
        }
        out = verify.verify_stream(tensor, io.BytesIO(raw), self.oracle, chunk_blocks=3)
        self.assertEqual(out["blocks"], 7)
        self.assertTrue(out["python_c_bitwise_equal"])

    def test_stream_rejects_bad_contract_and_length(self):
        raw = bytes(BLOCK_BYTES)
        t = {
            "name": "x",
            "type_id": 18,
            "type_name": "IQ3_XXS",
            "shape": [256],
            "byte_size": BLOCK_BYTES,
            "offset": 0,
        }
        for updates, payload, message in (
            ({"type_id": 20}, raw, "type ID 18"),
            ({"shape": [255]}, raw, "divisible by 256"),
            ({"byte_size": 97}, raw, "byte size disagrees"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                verify.verify_stream(t | updates, io.BytesIO(payload), self.oracle)
        with self.assertRaisesRegex(ValueError, "truncated tensor stream"):
            verify.verify_stream(t, io.BytesIO(raw[:-1]), self.oracle)
        with self.assertRaisesRegex(ValueError, "excess bytes"):
            verify.verify_stream(t, io.BytesIO(raw + b"x"), self.oracle)

    def test_inventory_checks_exact_ranges_and_artifact_identity(self):
        names = sorted(verify.EXPECTED)
        start = 100
        tensors = []
        bodies = {}
        for i, name in enumerate(names):
            raw = bytes([i + 1]) * BLOCK_BYTES
            tensors.append(
                {
                    "name": name,
                    "shape": [256],
                    "type_id": 18,
                    "type_name": "IQ3_XXS",
                    "offset": start,
                    "data_offset_relative": start - 40,
                    "byte_size": BLOCK_BYTES,
                }
            )
            bodies[f"bytes={start}-{start + BLOCK_BYTES - 1}"] = raw
            start += BLOCK_BYTES
        inventory = {
            "file": verify.ARTIFACT_FILE,
            "file_size": verify.ARTIFACT_SIZE,
            "artifact_sha256_pinned_not_recomputed": verify.ARTIFACT_SHA256,
            "data_offset": 40,
            "tensors": tensors,
        }

        def opener(req, timeout):
            a, b = map(int, req.headers["Range"].removeprefix("bytes=").split("-"))
            return Response(
                bodies[req.headers["Range"]], 206, f"bytes {a}-{b}/{verify.ARTIFACT_SIZE}"
            )

        with patch.object(verify, "EXPECTED", {t["name"] for t in tensors}):
            out = verify.verify_inventory(
                inventory, opener=opener, progress=lambda _: None, chunk_blocks=1
            )
            self.assertEqual(out["tensor_count"], 6)
            self.assertTrue(out["all_python_c_bitwise_equal"])

            def bad(req, timeout):
                return Response(bodies[req.headers["Range"]], 206, "bytes 0-97/11425259648")

            with self.assertRaisesRegex(ValueError, "unexpected Content-Range"):
                verify.verify_inventory(
                    inventory, opener=bad, progress=lambda _: None, chunk_blocks=1
                )


if __name__ == "__main__":
    unittest.main()
