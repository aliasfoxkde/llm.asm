#!/usr/bin/env python3
"""Tests F32 identity checks and malformed bounded streams."""

from __future__ import annotations

import io
import unittest

from verify_f32_iq3xxs_reader_inventory import verify_stream


class F32ReaderInventoryTests(unittest.TestCase):
    def test_direct_identity_including_nan_payload_bits(self):
        raw = bytes.fromhex("0000803f 0000c07f 00000080 00000000")
        t = {
            "name": "fixture",
            "shape": [4],
            "type_id": 0,
            "type_name": "F32",
            "byte_size": 16,
            "offset": 128,
        }
        x = verify_stream(t, io.BytesIO(raw), chunk_elements=2)
        self.assertTrue(x["reader_matches_direct_identity"])
        self.assertEqual(x["reader_f32_sha256"], x["direct_f32_sha256"])

    def test_rejects_bad_type_size_short_and_extra_data(self):
        raw = bytes(8)
        t = {
            "name": "fixture",
            "shape": [2],
            "type_id": 0,
            "type_name": "F32",
            "byte_size": 8,
            "offset": 0,
        }
        with self.assertRaisesRegex(ValueError, "type ID 0"):
            verify_stream(t | {"type_id": 30}, io.BytesIO(raw))
        with self.assertRaisesRegex(ValueError, "byte size"):
            verify_stream(t | {"byte_size": 12}, io.BytesIO(raw))
        with self.assertRaisesRegex(ValueError, "truncated"):
            verify_stream(t, io.BytesIO(raw[:-1]))
        with self.assertRaisesRegex(ValueError, "excess"):
            verify_stream(t, io.BytesIO(raw + b"x"))


if __name__ == "__main__":
    unittest.main()
