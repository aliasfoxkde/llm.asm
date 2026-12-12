import ctypes
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from gguf_q5_k import decode_q5_k
from verify_inkling_q5_k_projection_row import activation_vector, projection_python


ROOT = Path(__file__).resolve().parents[1]
ORACLE = ROOT / "scripts/reference/q5_k_projection_oracle.c"


class InklingQ5KProjectionTests(unittest.TestCase):
    def test_deterministic_activation_and_shape_validation(self):
        self.assertTrue(np.array_equal(activation_vector(64), activation_vector(64)))
        with self.assertRaisesRegex(ValueError, "matching"):
            projection_python(np.zeros(2, dtype=np.float32), np.zeros(3, dtype=np.float32))

    def test_python_and_compiled_c_projection_match(self):
        # One valid block: d=1, dmin=0, all scales=1 and varied 5-bit codes.
        blocks = bytearray(176 * 2)
        for b in range(2):
            start = b * 176
            blocks[start : start + 2] = b"\x00<"
            blocks[start + 4 : start + 16] = bytes([1] * 12)
            for i in range(32):
                blocks[start + 16 + i] = (i * 29 + b * 7) & 0xFF
                blocks[start + 48 + i] = (i * 13 + b * 17) & 0xFF
                blocks[start + 80 + i] = (i * 11 + b * 19) & 0xFF
                blocks[start + 112 + i] = (i * 23 + b * 3) & 0xFF
        raw = bytes(blocks)
        decoded = decode_q5_k(raw, (512,)).reshape(-1)
        activation = activation_vector(512)
        py_value = projection_python(decoded, activation)

        with tempfile.TemporaryDirectory(prefix="q5-k-projection-test-") as tmp:
            library = Path(tmp) / "oracle.so"
            subprocess.run(
                [
                    "gcc",
                    "-O2",
                    "-ffp-contract=off",
                    "-std=gnu11",
                    "-shared",
                    "-fPIC",
                    str(ORACLE),
                    "-o",
                    str(library),
                ],
                check=True,
            )
            oracle = ctypes.CDLL(str(library)).q5_k_row_projection
            oracle.argtypes = [
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
            ]
            oracle.restype = ctypes.c_int
            data = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
            act = (ctypes.c_float * 512).from_buffer_copy(activation.tobytes())
            c_value = ctypes.c_float()
            self.assertEqual(oracle(data, 2, act, ctypes.byref(c_value)), 0)
        self.assertEqual(
            np.asarray(py_value).view(np.uint32),
            np.asarray(c_value.value, dtype=np.float32).view(np.uint32),
        )


if __name__ == "__main__":
    unittest.main()
