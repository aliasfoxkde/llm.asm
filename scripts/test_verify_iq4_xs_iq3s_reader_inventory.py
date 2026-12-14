#!/usr/bin/env python3
"""Tests exact ranges and P1.91 parity checks through the generic IQ4_XS reader."""

from __future__ import annotations

import hashlib
import io
import unittest
from unittest.mock import patch

from gguf_iq4_xs import BLOCK_BYTES
from gguf_q2_to_asmbin import GGML_IQ4_XS, GGUF
from verify_actual_iq4_xs_iq3s_inventory import (
    ARTIFACT_FILE,
    ARTIFACT_SHA256,
    ARTIFACT_SIZE,
    EXPECTED,
)
from verify_iq4_xs_iq3s_reader_inventory import verify_inventory


class Response(io.BytesIO):
    def __init__(self, b, status, cr):
        super().__init__(b)
        self.status = status
        self.headers = {"Content-Range": cr}


class IQ4XSIQ3SReaderInventoryTests(unittest.TestCase):
    def test_reader_hashes_match_prior_and_ranges_are_exact(self):
        tensors = []
        bodies = {}
        previous = []
        for i, name in enumerate(sorted(EXPECTED)):
            raw = bytes([i + 1]) * BLOCK_BYTES
            start = 200 + i * BLOCK_BYTES
            rel = start - 100
            tensors.append(
                {
                    "name": name,
                    "shape": [256],
                    "type_id": 23,
                    "type_name": "IQ4_XS",
                    "offset": start,
                    "data_offset_relative": rel,
                    "byte_size": BLOCK_BYTES,
                }
            )
            bodies[f"bytes={start}-{start + BLOCK_BYTES - 1}"] = raw
            r = GGUF.__new__(GGUF)
            r.f = io.BytesIO(raw)
            r.tensors = {
                name: {"shape": (256,), "type": GGML_IQ4_XS, "start": 0, "nbytes": BLOCK_BYTES}
            }
            decoded = r.read_f32(name)
            previous.append(
                {
                    "name": name,
                    "payload_sha256": hashlib.sha256(raw).hexdigest(),
                    "decoded_f32_sha256": hashlib.sha256(
                        decoded.astype("<f4", copy=False).tobytes()
                    ).hexdigest(),
                }
            )
        inv = {
            "file": ARTIFACT_FILE,
            "file_size": ARTIFACT_SIZE,
            "artifact_sha256_pinned_not_recomputed": ARTIFACT_SHA256,
            "revision": "rev",
            "data_offset": 100,
            "tensors": tensors,
        }
        prior = {"artifact": ARTIFACT_FILE, "artifact_revision": "rev", "tensors": previous}

        def opener(q, timeout):
            a, b = map(int, q.headers["Range"].removeprefix("bytes=").split("-"))
            return Response(bodies[q.headers["Range"]], 206, f"bytes {a}-{b}/{ARTIFACT_SIZE}")

        with patch("verify_iq4_xs_iq3s_reader_inventory.EXPECTED", set(EXPECTED)):
            result = verify_inventory(
                inv, prior, opener=opener, progress=lambda _: None, chunk_blocks=1
            )
            self.assertEqual(result["tensor_count"], 10)
            self.assertTrue(result["all_reader_hashes_match_p1_91"])

            def bad(q, timeout):
                return Response(bodies[q.headers["Range"]], 206, "bytes 0-49/10608205952")

            with self.assertRaisesRegex(ValueError, "unexpected Content-Range"):
                verify_inventory(inv, prior, opener=bad, progress=lambda _: None, chunk_blocks=1)


if __name__ == "__main__":
    unittest.main()
