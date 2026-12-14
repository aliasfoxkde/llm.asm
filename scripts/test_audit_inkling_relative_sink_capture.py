#!/usr/bin/env python3
"""Tests for generic projection trace schema validation."""

from __future__ import annotations

import gzip
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from audit_inkling_relative_sink_capture import parse_projection_trace  # noqa: E402


class RelativeSinkCaptureAuditTests(unittest.TestCase):
    def test_parser_reads_f32_weight_and_tensor_values_from_gzip(self) -> None:
        content = (
            "format\tinkling-mul-mat-trace-v1\n"
            "prompt\tWhat is 1 + 1?\n"
            "prompt_token_count\t8\n"
            "weight_name\tnode_2010\noutput_name\tnode_2017\nweight_type_id\t0\n"
            "requested_occurrence\t0\nselected_occurrence\t0\nmatching_nodes_observed\t1\n"
            "weight_ne\t16,1025,1,1\nactivation_ne\t16,24,8,1\nprojection_ne\t1025,24,8,1\n"
            "weight_f32_hex\t0x1p+0\nactivation_hex\t0x1p+1\nprojection_hex\t0x1.8p+1\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv.gz"
            with gzip.open(path, "wt") as stream:
                stream.write(content)
            fields, values = parse_projection_trace(path)
        self.assertEqual(fields["output_name"], "node_2017")
        self.assertEqual(values["weight_f32_hex"].tolist(), [1.0])

    def test_parser_rejects_duplicate_fields(self) -> None:
        content = "format\tinkling-mul-mat-trace-v1\nprompt\ta\nprompt\tb\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            path.write_text(content)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                parse_projection_trace(path)


if __name__ == "__main__":
    unittest.main()
