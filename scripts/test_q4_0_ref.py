#!/usr/bin/env python3
"""Known-vector and deterministic error checks for the independent Q4_0 oracle."""

import hashlib
import json
import math
import random
import struct
import unittest

from q4_0_ref import BLOCK_BYTES, dequantize_q4_0, quantize_q4_0


class Q4_0ReferenceTests(unittest.TestCase):
    def test_zero_block_encoding_and_decode(self):
        packed = quantize_q4_0([0.0] * 32)
        self.assertEqual(len(packed), BLOCK_BYTES)
        self.assertEqual(packed, b"\x00\x80" + b"\x88" * 16)
        self.assertEqual(dequantize_q4_0(packed), [0.0] * 32)

    def test_constant_positive_and_negative_blocks(self):
        pos = quantize_q4_0([1.0] * 32)
        neg = quantize_q4_0([-1.0] * 32)
        self.assertEqual(pos, b"\x00\xb0" + b"\x00" * 16)
        self.assertEqual(neg, b"\x00\x30" + b"\x00" * 16)
        self.assertEqual(dequantize_q4_0(pos), [1.0] * 32)
        self.assertEqual(dequantize_q4_0(neg), [-1.0] * 32)

    def test_signed_extremum_tie_keeps_first_value(self):
        values = [-1.0] + [1.0] * 31
        packed = quantize_q4_0(values)
        self.assertEqual(packed[:2], b"\x00\x30")
        self.assertEqual(packed[2], 0xF0)
        decoded = dequantize_q4_0(packed)
        self.assertEqual(decoded[0], -1.0)
        self.assertEqual(decoded[1:], [0.875] * 31)

    def test_half_block_nibble_order_and_truncation(self):
        values = [0.0] * 32
        values[0] = 1.0
        values[1] = -0.0625
        values[16] = -0.0625
        packed = quantize_q4_0(values)
        self.assertEqual(packed[2], 0x90)
        self.assertEqual(packed[3], 0x89)

    def test_shapes_and_nonfinite_values_are_rejected(self):
        with self.assertRaises(ValueError):
            quantize_q4_0([0.0] * 31)
        with self.assertRaises(ValueError):
            dequantize_q4_0(b"\x00" * (BLOCK_BYTES - 1))
        with self.assertRaises(ValueError):
            quantize_q4_0([float("nan")] + [0.0] * 31)
        with self.assertRaises(ValueError):
            quantize_q4_0([float("inf")] + [0.0] * 31)


def error_report():
    rng = random.Random(0x514030)
    source = [rng.gauss(0.0, 0.75) for _ in range(4096)]
    packed = quantize_q4_0(source)
    decoded = dequantize_q4_0(packed)
    errors = [a - b for a, b in zip(source, decoded, strict=False)]
    mse = sum(e * e for e in errors) / len(errors)
    dot = sum(a * b for a, b in zip(source, decoded, strict=False))
    norm_a = math.sqrt(sum(a * a for a in source))
    norm_b = math.sqrt(sum(b * b for b in decoded))
    return {
        "seed": "0x514030",
        "values": len(source),
        "blocks": len(packed) // BLOCK_BYTES,
        "source_sha256_f32_le": hashlib.sha256(
            b"".join(struct.pack("<f", x) for x in source)
        ).hexdigest(),
        "packed_bytes": len(packed),
        "packed_sha256": hashlib.sha256(packed).hexdigest(),
        "mae": sum(abs(e) for e in errors) / len(errors),
        "rmse": math.sqrt(mse),
        "max_abs_error": max(abs(e) for e in errors),
        "cosine_similarity": dot / (norm_a * norm_b),
    }


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Q4_0ReferenceTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    print("Q4_0 deterministic error report:")
    print(json.dumps(error_report(), indent=2))
