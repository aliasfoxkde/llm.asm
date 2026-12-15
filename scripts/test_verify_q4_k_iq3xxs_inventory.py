#!/usr/bin/env python3
import io
import unittest
from typing import Any

from verify_q4_k_iq3xxs_inventory import verify_stream


class ActualQ4KInventoryTests(unittest.TestCase):
    argtypes: list[Any]
    oracle: Any
    restype: Any
    tempdir: Any

    @classmethod
    def setUpClass(cls):
        import ctypes
        import subprocess
        import tempfile
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        cls.tempdir = tempfile.TemporaryDirectory(prefix="q4-k-stream-test-")
        lib = Path(cls.tempdir.name) / "liboracle.so"
        subprocess.run(
            [
                "gcc",
                "-O2",
                "-std=gnu11",
                "-shared",
                "-fPIC",
                str(root / "scripts/reference/q4_k_upstream_oracle.c"),
                "-o",
                str(lib),
            ],
            check=True,
        )
        cls.oracle = ctypes.CDLL(str(lib)).ggml_q4_k_dequantize_fixture
        cls.oracle.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
        cls.oracle.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls):
        cls.tempdir.cleanup()

    def test_fixture_matches_compiled_oracle(self):
        tensor = {
            "name": "blk.0.attn_q.weight",
            "shape": [256],
            "type_id": 12,
            "type_name": "Q4_K",
            "offset": 0,
            "byte_size": 144,
        }
        raw = bytes.fromhex("003c 0000") + bytes(12) + bytes([0x99] * 128)
        result = verify_stream(tensor, io.BytesIO(raw), self.oracle)
        self.assertTrue(result["python_c_bitwise_equal"])
        self.assertEqual(result["blocks"], 1)

    def test_short_stream_rejected(self):
        tensor = {
            "name": "fixture",
            "shape": [256],
            "type_id": 12,
            "type_name": "Q4_K",
            "offset": 0,
            "byte_size": 144,
        }
        with self.assertRaisesRegex(ValueError, "truncated ranged"):
            verify_stream(tensor, io.BytesIO(bytes(143)), self.oracle)

    def test_inventory_size_rejected(self):
        tensor = {
            "name": "fixture",
            "shape": [256],
            "type_id": 12,
            "type_name": "Q4_K",
            "offset": 0,
            "byte_size": 143,
        }
        with self.assertRaisesRegex(ValueError, "byte size"):
            verify_stream(tensor, io.BytesIO(bytes(144)), self.oracle)


if __name__ == "__main__":
    unittest.main()
