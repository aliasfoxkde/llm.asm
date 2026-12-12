import struct
import unittest

import numpy as np

from ggml_q8_k import BLOCK_BYTES, dequantize_q8_k, quantize_q8_k
from verify_inkling_q5_k_full_projection import quantize_q8_k_activation


class GGMLQ8KTests(unittest.TestCase):
    def test_packed_blocks_match_p1_166_dequantized_activation(self):
        source = np.zeros(512, dtype=np.float32)
        source[0:4] = [1.0, -0.5, 0.25, -0.125]
        source[256:260] = [-2.0, 1.0, 0.5, -0.5]
        packed = quantize_q8_k(source)
        self.assertEqual(len(packed), 2 * BLOCK_BYTES)
        self.assertTrue(
            np.array_equal(dequantize_q8_k(packed, source.size), quantize_q8_k_activation(source))
        )
        for block in range(2):
            offset = block * BLOCK_BYTES
            codes = np.frombuffer(packed, dtype=np.int8, count=256, offset=offset + 4)
            sums = np.frombuffer(packed, dtype="<i2", count=16, offset=offset + 260)
            self.assertTrue(
                np.array_equal(sums, codes.astype(np.int16).reshape(16, 16).sum(axis=1))
            )

    def test_zero_block_and_invalid_shapes(self):
        packed = quantize_q8_k(np.zeros(256, dtype=np.float32))
        self.assertEqual(struct.unpack_from("<f", packed)[0], 0.0)
        self.assertEqual(np.count_nonzero(packed[4:]), 0)
        with self.assertRaisesRegex(ValueError, "complete 256-value blocks"):
            quantize_q8_k(np.zeros(255, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "finite"):
            quantize_q8_k(np.full(256, np.nan, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "exactly"):
            dequantize_q8_k(bytes(4), 256)


if __name__ == "__main__":
    unittest.main()
