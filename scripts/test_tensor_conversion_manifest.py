#!/usr/bin/env python3
"""Tests for auditable single-tensor conversion manifests."""

from __future__ import annotations

import copy
import unittest

from repack_gguf_q8_0 import repack_q8_0_split_rows
from tensor_conversion_manifest import (
    build_q8_0_conversion_manifest,
    validate_q8_0_conversion_manifest,
)


def fixture():
    source = bytes.fromhex("003c") + bytes(range(32))
    target = repack_q8_0_split_rows(source, 1, 32)
    manifest = build_q8_0_conversion_manifest(
        source_name="blk.6.attn_q.weight",
        source_shape=(1, 32),
        source_payload=source,
        target_payload=target,
    )
    return source, target, manifest


class TensorConversionManifestTest(unittest.TestCase):
    def test_valid_manifest_records_layout_hashes_and_nonloadable_identity(self) -> None:
        source, target, manifest = fixture()
        validate_q8_0_conversion_manifest(manifest, source, target)
        self.assertEqual(manifest["source"]["payload_bytes"], 34)
        self.assertEqual(manifest["target"]["payload_bytes"], 34)
        self.assertFalse(manifest["runtime_identity_assigned"])
        self.assertFalse(manifest["runtime_loadable"])

    def test_wrong_source_or_target_hash_rejects(self) -> None:
        source, target, manifest = fixture()
        bad = copy.deepcopy(manifest)
        bad["source"]["payload_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            validate_q8_0_conversion_manifest(bad, source, target)
        bad = copy.deepcopy(manifest)
        bad["target"]["layout_id"] = 9
        with self.assertRaisesRegex(ValueError, "target tensor representation"):
            validate_q8_0_conversion_manifest(bad, source, target)

    def test_shape_and_runtime_claim_mutations_reject(self) -> None:
        source, target, manifest = fixture()
        bad = copy.deepcopy(manifest)
        bad["target"]["shape_rows_columns"] = [32, 1]
        with self.assertRaisesRegex(ValueError, "shapes differ"):
            validate_q8_0_conversion_manifest(bad, source, target)
        bad = copy.deepcopy(manifest)
        bad["runtime_loadable"] = True
        with self.assertRaisesRegex(ValueError, "must not claim"):
            validate_q8_0_conversion_manifest(bad, source, target)

    def test_bad_source_payload_shape_rejects(self) -> None:
        source = bytes(33)
        with self.assertRaisesRegex(ValueError, "source payload length"):
            build_q8_0_conversion_manifest(
                source_name="x",
                source_shape=(1, 32),
                source_payload=source,
                target_payload=bytes(34),
            )


if __name__ == "__main__":
    unittest.main()
