#!/usr/bin/env python3
"""Tests for broadcast table-minus-sink subtraction."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from verify_inkling_table_sink_sub import broadcast_subtract, parse_sub_trace  # noqa: E402


class TableSinkSubTests(unittest.TestCase):
    def test_sink_broadcasts_over_every_relative_position(self) -> None:
        table = np.full(1025 * 24 * 8, 5.0, dtype=np.float32)
        sink = np.arange(24 * 8, dtype=np.float32)
        output = broadcast_subtract(table, sink)
        shaped = output[0]
        self.assertEqual(shaped.shape, (24, 1025))
        for token in (0, 7):
            for head in (0, 23):
                expected = np.float32(5.0 - sink[token * 24 + head])
                np.testing.assert_array_equal(
                    output[token, head], np.full(1025, expected, dtype=np.float32)
                )

    def test_rejects_wrong_tensor_sizes(self) -> None:
        with self.assertRaisesRegex(ValueError, "unexpected lengths"):
            broadcast_subtract(np.zeros(4, dtype=np.float32), np.zeros(2, dtype=np.float32))

    def test_parse_sub_trace_rejects_wrong_format(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            path.write_text("format\twrong-format\nprompt\tx\n")
            with self.assertRaisesRegex(ValueError, "unsupported table-sink subtraction trace"):
                parse_sub_trace(path)

    def test_parse_sub_trace_rejects_missing_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            path.write_text("format\tinkling-table-sink-sub-trace-v1\nprompt\tx\n")
            with self.assertRaisesRegex(ValueError, "schema mismatch"):
                parse_sub_trace(path)

    def test_parse_sub_trace_handles_gzip(self) -> None:
        import gzip

        content = (
            "format\tinkling-table-sink-sub-trace-v1\n"
            "prompt\tWhat is 1 + 1?\n"
            "prompt_token_count\t8\n"
            "visit_index\t0\n"
            "state_slot\t11\n"
            "table_weight_node\tnode_2010\n"
            "table_output_node\tnode_2017\n"
            "output_name\tnode_2020\n"
            "matching_sub_nodes_for_visits\t1\n"
            "table_ne\t1025,24,8,1\n"
            "sink_ne\t24,8,1,1\n"
            "output_ne\t1025,24,8,1\n"
            "table_input_hex\t0x1p+0\n"
            "sink_input_hex\t0x1p+0\n"
            "output_hex\t0x1p+0\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv.gz"
            with gzip.open(path, "wt") as f:
                f.write(content)
            fields, _ = parse_sub_trace(path)
        self.assertEqual(fields["state_slot"], "11")


if __name__ == "__main__":
    unittest.main()
