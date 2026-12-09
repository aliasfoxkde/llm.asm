import struct
import subprocess
import unittest
from pathlib import Path

import numpy as np

from ggml_q8_0 import dequantize_q8_0, quantize_q8_0

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build/test_iq4_nl_runtime"


class Q8_0QuantizerTests(unittest.TestCase):
    def test_python_bytes_match_pinned_c_transcription(self):
        rng = np.random.default_rng(0x080)
        for count in (32, 256, 1152, 9216):
            x = rng.normal(0, 0.9, count).astype(np.float32)
            if count >= 32:
                x[:32] = np.linspace(-1, 1, 32, dtype=np.float32)
            payload = struct.pack("<I", count // 32) + x.astype("<f4").tobytes()
            runtime = subprocess.run([str(BIN), "--quantize"], input=payload,
                                     capture_output=True, check=True)
            oracle = subprocess.run([str(BIN), "--quantize-oracle"], input=payload,
                                    capture_output=True, check=True)
            expected = quantize_q8_0(x)
            self.assertEqual(runtime.stdout, oracle.stdout)
            self.assertEqual(runtime.stdout, expected)
            self.assertEqual(len(dequantize_q8_0(runtime.stdout, count)), count)

    def test_invalid_shapes_and_nonfinite_values(self):
        with self.assertRaises(ValueError):
            quantize_q8_0(np.ones(31, dtype=np.float32))
        with self.assertRaises(ValueError):
            quantize_q8_0(np.asarray([np.nan] * 32, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
