#!/usr/bin/env python3
"""Deterministic safety checks for extracting a CC7.0 PTX entry."""

import unittest

from extract_volta_kernel_ptx import ENTRY_SOURCES, extract_entry


class ExtractVoltaEntryTests(unittest.TestCase):
    def test_extracts_only_requested_balanced_entry(self) -> None:
        source = """.visible .entry unrelated() { ret; }
.visible .entry matvec_t2q() { { .reg .b32 %r; } ret; }
.visible .entry later() { ret; }
"""
        result = extract_entry(source, "matvec_t2q")
        self.assertTrue(result.startswith(".visible .entry matvec_t2q()"))
        self.assertTrue(result.endswith("{ { .reg .b32 %r; } ret; }"))
        self.assertNotIn("unrelated", result)
        self.assertNotIn("later", result)

    def test_rejects_mma_entry(self) -> None:
        source = ".visible .entry matvec_t2q() { mma.sync.aligned; ret; }"
        with self.assertRaisesRegex(ValueError, "CC7.0-incompatible instruction mma.sync"):
            extract_entry(source, "matvec_t2q")

    def test_canonical_batched_entry_excludes_mma(self) -> None:
        source = ENTRY_SOURCES["matmul_t2q"].read_text()
        result = extract_entry(source, "matmul_t2q")
        self.assertTrue(result.startswith(".visible .entry matmul_t2q("))
        self.assertNotRegex(result, r"\b(?:mma\.sync|ldmatrix|griddepcontrol)\b")

    def test_canonical_q8_matvec_has_volta_safe_entry(self) -> None:
        source = ENTRY_SOURCES["matvec_q8"].read_text()
        result = extract_entry(source, "matvec_q8")
        self.assertTrue(result.startswith(".visible .entry matvec_q8("))
        self.assertNotRegex(result, r"\b(?:mma\.sync|ldmatrix|griddepcontrol)\b")

    def test_rejects_missing_entry(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing canonical PTX entry"):
            extract_entry(".visible .entry other() { ret; }", "matvec_t2q")


if __name__ == "__main__":
    unittest.main()
