#!/usr/bin/env python3
"""Tests exact pinned header response validation."""

from __future__ import annotations

import hashlib
import unittest

from inventory_iq3_xxs_header import SIZE, validate_header_response


class IQ3XXSHeaderTests(unittest.TestCase):
    def test_exact_range_length_and_hash(self):
        raw = b"header-fixture"
        digest = hashlib.sha256(raw).hexdigest()
        import inventory_iq3_xxs_header as module

        old_end, old_sha = module.HEADER_END, module.HEADER_SHA
        try:
            module.HEADER_END = len(raw) - 1
            module.HEADER_SHA = digest
            self.assertEqual(
                validate_header_response(
                    206, {"Content-Range": f"bytes 0-{len(raw) - 1}/{SIZE}"}, raw
                ),
                digest,
            )
            with self.assertRaisesRegex(ValueError, "HTTP 206"):
                validate_header_response(
                    200, {"Content-Range": f"bytes 0-{len(raw) - 1}/{SIZE}"}, raw
                )
            with self.assertRaisesRegex(ValueError, "Content-Range"):
                validate_header_response(206, {"Content-Range": "bytes 1-2/3"}, raw)
            with self.assertRaisesRegex(ValueError, "SHA256"):
                validate_header_response(
                    206, {"Content-Range": f"bytes 0-{len(raw) - 1}/{SIZE}"}, b"Header-fixture"
                )
            with self.assertRaisesRegex(ValueError, "header range length mismatch"):
                validate_header_response(
                    206, {"Content-Range": f"bytes 0-{len(raw) - 1}/{SIZE}"}, b"short"
                )
        finally:
            module.HEADER_END = old_end
            module.HEADER_SHA = old_sha


if __name__ == "__main__":
    unittest.main()
