import ctypes
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from gguf_q2_to_asmbin import GGML_Q2_0, GGUF

ROOT = Path(__file__).resolve().parents[1]


class Q2OracleTests(unittest.TestCase):
    def test_reader_matches_oracle_for_group64_and_128(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp) / "q2.so"
            subprocess.run(
                [
                    "gcc",
                    "-O2",
                    "-shared",
                    "-fPIC",
                    str(ROOT / "scripts/reference/q2_0_upstream_oracle.c"),
                    "-o",
                    str(lib),
                ],
                check=True,
            )
            oracle = ctypes.CDLL(str(lib)).ggml_q2_0_dequantize_fixture
            oracle.argtypes = [
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_float),
            ]
            for group in (64, 128):
                # Two blocks exercise all four codes, subnormal scale, and block boundaries.
                raw = bytes.fromhex("0100" + "e4" * (group // 4) + "003c" + "1b" * (group // 4))
                reader = GGUF.__new__(GGUF)
                reader.f = __import__("io").BytesIO(raw)
                reader.tensors = {
                    "fixture": {
                        "shape": (group * 2,),
                        "type": GGML_Q2_0,
                        "start": 0,
                        "nbytes": len(raw),
                        "q2_group": group,
                    }
                }
                actual = reader.read_f32("fixture")
                expected = np.empty(group * 2, dtype=np.float32)
                src = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
                out = (ctypes.c_float * expected.size).from_buffer(expected)  # type: ignore[arg-type]
                self.assertEqual(oracle(src, 2, group, out), 0)
                np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))

    def test_reader_rejects_invalid_q2_layout(self):
        reader = GGUF.__new__(GGUF)
        reader.f = __import__("io").BytesIO(b"\0" * 18)
        reader.tensors = {"bad": {"shape": (65,), "type": GGML_Q2_0, "start": 0, "nbytes": 18}}
        with self.assertRaises((AssertionError, ValueError)):
            reader.read_f32("bad")

    def test_reader_rejects_ambiguous_group_instead_of_silent_wrong_decode(self):
        reader = GGUF.__new__(GGUF)
        reader.f = __import__("io").BytesIO(b"\0" * 36)
        reader.tensors = {
            "ambiguous": {"shape": (128,), "type": GGML_Q2_0, "start": 0, "nbytes": 36}
        }
        with self.assertRaisesRegex(ValueError, "ambiguous Q2_0 group size"):
            reader.read_f32("ambiguous")


if __name__ == "__main__":
    unittest.main()
