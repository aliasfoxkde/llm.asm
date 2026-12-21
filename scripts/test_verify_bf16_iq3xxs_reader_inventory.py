#!/usr/bin/env python3
"""Tests bounded BF16 direct-expansion reader parity and malformed streams."""

from __future__ import annotations

import io
import unittest

from verify_bf16_iq3xxs_reader_inventory import verify_stream


class BF16ReaderInventoryTests(unittest.TestCase):
    def test_direct_expansion_parity_and_hashes(self):
        raw = bytes.fromhex("803f20c001000000000080ff")
        tensor = {
            "name": "fixture",
            "shape": [6],
            "type_id": 30,
            "type_name": "BF16",
            "byte_size": len(raw),
            "offset": 64,
        }
        result = verify_stream(tensor, io.BytesIO(raw), chunk_elements=2)
        self.assertTrue(result["reader_matches_direct_expansion"])
        self.assertEqual(result["reader_f32_sha256"], result["direct_expansion_f32_sha256"])

    def test_rejects_invalid_layout_and_short_or_extra_bytes(self):
        raw = bytes.fromhex("803f20c0")
        tensor = {
            "name": "fixture",
            "shape": [2],
            "type_id": 30,
            "type_name": "BF16",
            "byte_size": 4,
            "offset": 0,
        }
        with self.assertRaisesRegex(ValueError, "type ID 30"):
            verify_stream(tensor | {"type_id": 16}, io.BytesIO(raw))
        with self.assertRaisesRegex(ValueError, "byte size"):
            verify_stream(tensor | {"byte_size": 6}, io.BytesIO(raw))
        with self.assertRaisesRegex(ValueError, "truncated"):
            verify_stream(tensor, io.BytesIO(raw[:-1]))
        with self.assertRaisesRegex(ValueError, "excess"):
            verify_stream(tensor, io.BytesIO(raw + b"0"))


if __name__ == "__main__":
    unittest.main()
