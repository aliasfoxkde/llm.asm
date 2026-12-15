#!/usr/bin/env python3
"""Tests streamed Q8_0 source-oracle parity and exact range validation."""

from __future__ import annotations

import io
import unittest
from typing import Any

from verify_q8_0_iq3xxs_inventory import (
    FILE,
    REV,
    SHA,
    SIZE,
    compile_oracle,
    verify_inventory,
    verify_stream,
)


class Response(io.BytesIO):
    def __init__(self, raw, status, content_range):
        super().__init__(raw)
        self.status = status
        self.headers = {"Content-Range": content_range}


class Q8IQ3XXSInventoryTests(unittest.TestCase):
    temp: Any
    oracle: Any

    @classmethod
    def setUpClass(cls):
        cls.temp, cls.oracle = compile_oracle()

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_stream_oracle_and_malformed_inputs(self):
        raw = bytes.fromhex("003c") + bytes(range(32)) + bytes.fromhex("0040") + bytes((255,)) * 32
        t = {
            "name": "fixture",
            "shape": [64],
            "type_id": 8,
            "type_name": "Q8_0",
            "byte_size": 68,
            "offset": 0,
        }
        self.assertTrue(
            verify_stream(t, io.BytesIO(raw), self.oracle, chunk_blocks=1)[
                "reader_matches_c_oracle"
            ]
        )
        with self.assertRaisesRegex(ValueError, "type ID 8"):
            verify_stream(t | {"type_id": 0}, io.BytesIO(raw), self.oracle)
        with self.assertRaisesRegex(ValueError, "divisible by 32"):
            verify_stream(t | {"shape": [63]}, io.BytesIO(raw), self.oracle)
        with self.assertRaisesRegex(ValueError, "truncated"):
            verify_stream(t, io.BytesIO(raw[:-1]), self.oracle)
        with self.assertRaisesRegex(ValueError, "excess"):
            verify_stream(t, io.BytesIO(raw + b"x"), self.oracle)

    def test_five_exact_ranges_match(self):
        names = [f"tensor-{i}" for i in range(5)]
        tensors = []
        bodies = {}
        for i, name in enumerate(names):
            start = 200 + i * 34
            raw = bytes.fromhex("003c") + bytes([i]) * 32
            tensors.append(
                {
                    "name": name,
                    "shape": [32],
                    "type_id": 8,
                    "type_name": "Q8_0",
                    "offset": start,
                    "data_offset_relative": start - 100,
                    "byte_size": 34,
                }
            )
            bodies[f"bytes={start}-{start + 33}"] = raw
        inv = {
            "file": FILE,
            "revision": REV,
            "file_size": SIZE,
            "artifact_sha256_pinned_not_recomputed": SHA,
            "data_offset": 100,
            "tensors": tensors,
        }

        def opener(request, timeout):
            key = request.headers["Range"]
            start, end = map(int, key[6:].split("-"))
            return Response(bodies[key], 206, f"bytes {start}-{end}/{SIZE}")

        result = verify_inventory(inv, opener=opener, progress=lambda _: None, chunk_blocks=1)
        self.assertEqual(result["tensor_count"], 5)
        self.assertEqual(result["total_payload_bytes"], 170)

        def bad(request, timeout):
            return Response(bodies[request.headers["Range"]], 200, "")

        with self.assertRaisesRegex(ValueError, "HTTP 206"):
            verify_inventory(inv, opener=bad, progress=lambda _: None, chunk_blocks=1)


if __name__ == "__main__":
    unittest.main()
