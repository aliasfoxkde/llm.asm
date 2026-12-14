#!/usr/bin/env python3
import hashlib
import io
import unittest

from gguf_iq4_nl import BLOCK_BYTES, decode_iq4_nl
from verify_iq4_nl_iq3xxs_reader_inventory import verify_stream


class IQ4NLReaderInventoryTests(unittest.TestCase):
    def test_reader_matches_standalone_hash(self):
        raw = bytes(BLOCK_BYTES * 2)
        values = decode_iq4_nl(raw, (64,))
        expected = {
            "decoded_f32_sha256": hashlib.sha256(values.tobytes()).hexdigest(),
            "payload_sha256": hashlib.sha256(raw).hexdigest(),
        }
        t = {
            "name": "fixture",
            "shape": [64],
            "type_id": 20,
            "type_name": "IQ4_NL",
            "byte_size": len(raw),
            "offset": 0,
        }
        x = verify_stream(t, io.BytesIO(raw), expected, chunk_blocks=1)
        self.assertTrue(x["reader_matches_standalone_and_payload"])

    def test_rejects_bad_type_size_and_streams(self):
        raw = bytes(BLOCK_BYTES)
        t = {
            "name": "fixture",
            "shape": [32],
            "type_id": 20,
            "type_name": "IQ4_NL",
            "byte_size": BLOCK_BYTES,
            "offset": 0,
        }
        e = {"decoded_f32_sha256": "0" * 64, "payload_sha256": hashlib.sha256(raw).hexdigest()}
        with self.assertRaisesRegex(ValueError, "type ID"):
            verify_stream(t | {"type_id": 0}, io.BytesIO(raw), e)
        with self.assertRaisesRegex(ValueError, "byte size"):
            verify_stream(t | {"byte_size": BLOCK_BYTES - 1}, io.BytesIO(raw), e)
        with self.assertRaisesRegex(ValueError, "truncated"):
            verify_stream(t, io.BytesIO(raw[:-1]), e)
        with self.assertRaisesRegex(ValueError, "excess"):
            verify_stream(t, io.BytesIO(raw + b"x"), e)
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            verify_stream(t, io.BytesIO(raw), e)


if __name__ == "__main__":
    unittest.main()
