#!/usr/bin/env python3
"""Tests actual-range validation through the generic IQ3_XXS reader."""

from __future__ import annotations
import io
import unittest
from unittest.mock import patch
from verify_iq3_xxs_iq3s_reader_inventory import verify_inventory
from verify_actual_iq3_xxs_iq3s_inventory import (
    ARTIFACT_FILE,
    ARTIFACT_SIZE,
    ARTIFACT_SHA256,
    EXPECTED,
)


class Response(io.BytesIO):
    def __init__(self, raw, status, content_range):
        super().__init__(raw)
        self.status = status
        self.headers = {"Content-Range": content_range}


class IQ3XXSIQ3SReaderInventoryTests(unittest.TestCase):
    def test_range_and_oracle_hash_parity(self):
        names = sorted(EXPECTED)
        records = []
        bodies = {}
        base = 100
        prior_records = []
        tensors = []
        for i, name in enumerate(names):
            raw = bytes([i + 1]) * 98
            start = base + i * 98
            rel = start - 40
            out_hash = "0" * 64
            payload_hash = __import__("hashlib").sha256(raw).hexdigest()
            t = {
                "name": name,
                "shape": [256],
                "type_id": 18,
                "type_name": "IQ3_XXS",
                "offset": start,
                "data_offset_relative": rel,
                "byte_size": 98,
            }
            tensors.append(t)
            bodies[f"bytes={start}-{start + 97}"] = raw
            # Build expected decoded hash from the reader itself, which serves as a deterministic fixture oracle.
            from gguf_q2_to_asmbin import GGUF, GGML_IQ3_XXS

            reader = GGUF.__new__(GGUF)
            reader.f = io.BytesIO(raw)
            reader.tensors = {
                name: {"shape": (256,), "type": GGML_IQ3_XXS, "start": 0, "nbytes": 98}
            }
            values = reader.read_f32(name)
            out_hash = (
                __import__("hashlib").sha256(values.astype("<f4", copy=False).tobytes()).hexdigest()
            )
            prior_records.append(
                {"name": name, "payload_sha256": payload_hash, "decoded_f32_sha256": out_hash}
            )
        inv = {
            "file": ARTIFACT_FILE,
            "file_size": ARTIFACT_SIZE,
            "artifact_sha256_pinned_not_recomputed": ARTIFACT_SHA256,
            "revision": "rev",
            "data_offset": 40,
            "tensors": tensors,
        }
        prior = {
            "artifact": ARTIFACT_FILE,
            "artifact_revision": "rev",
            "tensors": [
                {
                    "name": r["name"],
                    "payload_sha256": r["payload_sha256"],
                    "decoded_f32_sha256": r["decoded_f32_sha256"],
                }
                for r in prior_records
            ],
        }

        def opener(req, timeout):
            a, b = map(int, req.headers["Range"].removeprefix("bytes=").split("-"))
            return Response(bodies[req.headers["Range"]], 206, f"bytes {a}-{b}/{ARTIFACT_SIZE}")

        with patch("verify_iq3_xxs_iq3s_reader_inventory.EXPECTED", set(names)):
            result = verify_inventory(
                inv, prior, opener=opener, progress=lambda _: None, chunk_blocks=1
            )
        self.assertEqual(result["tensor_count"], 6)
        self.assertTrue(result["all_reader_hashes_match_p1_99"])

        def bad(req, timeout):
            return Response(bodies[req.headers["Range"]], 206, "bytes 0-97/11425259648")

        with patch(
            "verify_iq3_xxs_iq3s_reader_inventory.EXPECTED", set(names)
        ), self.assertRaisesRegex(ValueError, "unexpected Content-Range"):
            verify_inventory(inv, prior, opener=bad, progress=lambda _: None, chunk_blocks=1)


if __name__ == "__main__":
    unittest.main()
