#!/usr/bin/env python3
import hashlib
import io
import unittest

from gguf_q4_k import decode_q4_k
from verify_q4_k_iq3xxs_reader_inventory import verify_stream


class Q4KReaderInventoryTests(unittest.TestCase):
    def test_generic_reader_matches_standalone_hash(self):
        raw = bytes.fromhex("003c 0000") + bytes(12) + bytes([0x99] * 128)
        vals = decode_q4_k(raw, (256,))
        expected = {
            "decoded_f32_sha256": hashlib.sha256(vals.tobytes()).hexdigest(),
            "payload_sha256": hashlib.sha256(raw).hexdigest(),
        }
        t = {
            "name": "fixture",
            "shape": [256],
            "type_id": 12,
            "type_name": "Q4_K",
            "byte_size": len(raw),
            "offset": 64,
        }
        r = verify_stream(t, io.BytesIO(raw), expected, chunk_blocks=1)
        self.assertTrue(r["reader_matches_standalone_and_payload"])

    def test_rejects_identity_layout_and_stream_errors(self):
        raw = bytes(144)
        t = {
            "name": "fixture",
            "shape": [256],
            "type_id": 12,
            "type_name": "Q4_K",
            "byte_size": 144,
            "offset": 0,
        }
        e = {"decoded_f32_sha256": "0" * 64, "payload_sha256": hashlib.sha256(raw).hexdigest()}
        with self.assertRaisesRegex(ValueError, "type ID"):
            verify_stream(t | {"type_id": 0}, io.BytesIO(raw), e)
        with self.assertRaisesRegex(ValueError, "byte size"):
            verify_stream(t | {"byte_size": 143}, io.BytesIO(raw), e)
        with self.assertRaisesRegex(ValueError, "truncated"):
            verify_stream(t, io.BytesIO(raw[:-1]), e)
        with self.assertRaisesRegex(ValueError, "excess"):
            verify_stream(t, io.BytesIO(raw + b"x"), e)
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            verify_stream(t, io.BytesIO(raw), e)


if __name__ == "__main__":
    unittest.main()
