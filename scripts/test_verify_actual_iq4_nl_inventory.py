#!/usr/bin/env python3
import io
import unittest
from typing import Any

from verify_actual_iq4_nl_inventory import verify_stream


class ActualIQ4NLInventoryTests(unittest.TestCase):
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
        cls.tempdir = tempfile.TemporaryDirectory(prefix="iq4-nl-stream-test-")
        lib = Path(cls.tempdir.name) / "liboracle.so"
        subprocess.run(
            [
                "gcc",
                "-O2",
                "-std=gnu11",
                "-shared",
                "-fPIC",
                str(root / "scripts/reference/iq4_nl_upstream_oracle.c"),
                "-o",
                str(lib),
            ],
            check=True,
        )
        cls.oracle = ctypes.CDLL(str(lib)).ggml_iq4_nl_dequantize_fixture
        cls.oracle.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
        cls.oracle.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls):
        cls.tempdir.cleanup()

    def test_streamed_fixture_matches_oracle(self):
        tensor = {
            "name": "blk.2.ffn_down_exps.weight",
            "shape": [64],
            "type_id": 20,
            "type_name": "IQ4_NL",
            "offset": 0,
            "byte_size": 36,
        }
        raw = (
            bytes.fromhex("003c") + bytes(range(16)) + bytes.fromhex("0038") + bytes(range(16, 32))
        )
        result = verify_stream(tensor, io.BytesIO(raw), self.oracle)
        self.assertTrue(result["python_c_bitwise_equal"])
        self.assertEqual(result["blocks"], 2)

    def test_short_stream_rejected(self):
        tensor = {
            "name": "blk.2.ffn_down_exps.weight",
            "shape": [32],
            "type_id": 20,
            "type_name": "IQ4_NL",
            "offset": 0,
            "byte_size": 18,
        }
        with self.assertRaisesRegex(ValueError, "truncated ranged"):
            verify_stream(tensor, io.BytesIO(bytes(17)), self.oracle)

    def test_wrong_inventory_byte_size_rejected(self):
        tensor = {
            "name": "blk.2.ffn_down_exps.weight",
            "shape": [32],
            "type_id": 20,
            "type_name": "IQ4_NL",
            "offset": 0,
            "byte_size": 17,
        }
        with self.assertRaisesRegex(ValueError, "byte size"):
            verify_stream(tensor, io.BytesIO(bytes(18)), self.oracle)


if __name__ == "__main__":
    unittest.main()
