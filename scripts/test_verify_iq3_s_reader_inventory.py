#!/usr/bin/env python3
"""Tests actual-range IQ3_S generic-reader parity against direct decoder evidence."""

from __future__ import annotations

import hashlib
import io
import unittest

import numpy as np

from gguf_iq3_s import BLOCK_BYTES, decode_iq3_s
from verify_iq3_s_reader_inventory import verify_stream


class IQ3SReaderInventoryTests(unittest.TestCase):
    def test_chunked_reader_output_matches_direct_decoder_hash(self):
        rng = np.random.default_rng(6501)
        blocks = 11
        raw = rng.integers(0, 256, blocks * BLOCK_BYTES, dtype=np.uint8).tobytes()
        raw_array = bytearray(raw)
        for i in range(blocks):
            half = ("003c", "00b8", "0034", "00bc", "0040")[i % 5]
            raw_array[i * BLOCK_BYTES : i * BLOCK_BYTES + 2] = bytes.fromhex(half)
        raw = bytes(raw_array)
        direct = decode_iq3_s(raw, (blocks * 256,)).astype("<f4", copy=False)
        tensor = {
            "name": "fixture.weight",
            "type_id": 21,
            "type_name": "IQ3_S",
            "shape": [blocks * 256],
            "byte_size": len(raw),
            "offset": 100,
        }
        reference = {
            "name": "fixture.weight",
            "type_id": 21,
            "shape": [blocks * 256],
            "payload_bytes": len(raw),
            "payload_sha256": hashlib.sha256(raw).hexdigest(),
            "decoded_f32_sha256": hashlib.sha256(direct.tobytes()).hexdigest(),
        }
        result = verify_stream(tensor, reference, io.BytesIO(raw), chunk_blocks=4)
        self.assertTrue(result["matches_p1_63_payload"])
        self.assertTrue(result["matches_p1_63_oracle_f32"])
        self.assertEqual(result["blocks"], blocks)

    def test_reader_path_rejects_wrong_reference_hash_or_truncation(self):
        raw = bytes(BLOCK_BYTES)
        tensor = {
            "name": "fixture.weight",
            "type_id": 21,
            "type_name": "IQ3_S",
            "shape": [256],
            "byte_size": BLOCK_BYTES,
            "offset": 100,
        }
        reference = {
            "name": "fixture.weight",
            "type_id": 21,
            "shape": [256],
            "payload_bytes": BLOCK_BYTES,
            "payload_sha256": "bad",
            "decoded_f32_sha256": hashlib.sha256(bytes(256 * 4)).hexdigest(),
        }
        with self.assertRaisesRegex(ValueError, "payload hash differs"):
            verify_stream(tensor, reference, io.BytesIO(raw))
        with self.assertRaisesRegex(ValueError, "truncated ranged"):
            verify_stream(
                tensor,
                reference | {"payload_sha256": hashlib.sha256(raw).hexdigest()},
                io.BytesIO(raw[:-1]),
            )


if __name__ == "__main__":
    unittest.main()
