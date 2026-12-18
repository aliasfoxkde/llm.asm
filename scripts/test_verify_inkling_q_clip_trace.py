#!/usr/bin/env python3
"""Focused tests for the Qcur trace parser and source-equation reference."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from verify_inkling_q_clip_trace import clip_projection, parse_named_trace  # noqa: E402


class QClipTraceTests(unittest.TestCase):
    def test_parser_reads_versioned_header_and_f32_values(self) -> None:
        content = (
            "format\tinkling-named-tensor-trace-v1\n"
            "prompt\tWhat is 1 + 1?\n"
            "prompt_token_count\t8\n"
            "tensor_name\tQcur-11\n"
            "requested_occurrence\t0\n"
            "selected_occurrence\t0\n"
            "matching_callback_nodes\t1\n"
            "operation_id\t6\n"
            "tensor_ne\t128,24,8,1\n"
            "input0_ne\t128,24,8,1\n"
            "input1_ne\t1,1,8,1\n"
            "input0_hex\t0x1p+0\ninput1_hex\t0x1p+0\noutput_hex\t0x1p+0\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            path.write_text(content)
            fields, values = parse_named_trace(path)
        self.assertEqual(fields["tensor_name"], "Qcur-11")
        self.assertEqual(values["input0_hex"].tolist(), [1.0])

    def test_parser_rejects_duplicate_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            path.write_text("format\tinkling-named-tensor-trace-v1\nprompt\tx\nprompt\ty\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                parse_named_trace(path)

    def test_clip_reference_bounds_each_head_row_at_threshold(self) -> None:
        projection = np.zeros(3072, dtype=np.float32)
        projection.reshape(24, 128)[:, :2] = 100.0
        scales = np.ones((24, 128), dtype=np.float32)
        clipped = clip_projection(projection, scales).reshape(24, 128)
        norms = np.sqrt(np.sum(clipped.astype(np.float64) ** 2, axis=1))
        self.assertTrue(np.all(norms <= 22.6275))
        self.assertTrue(np.all(norms > 22.62))

    def test_parser_rejects_wrong_format(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            path.write_text("format\twrong-format\nprompt\tx\n")
            with self.assertRaisesRegex(ValueError, "unsupported named tensor trace format"):
                parse_named_trace(path)

    def test_parser_rejects_missing_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            path.write_text("format\tinkling-named-tensor-trace-v1\nprompt\tx\n")
            with self.assertRaisesRegex(ValueError, "do not match the versioned schema"):
                parse_named_trace(path)

    def test_parser_handles_gzip(self) -> None:
        import gzip

        content = (
            "format\tinkling-named-tensor-trace-v1\n"
            "prompt\tWhat is 1 + 1?\n"
            "prompt_token_count\t8\n"
            "tensor_name\tQcur-11\n"
            "requested_occurrence\t0\n"
            "selected_occurrence\t0\n"
            "matching_callback_nodes\t1\n"
            "operation_id\t6\n"
            "tensor_ne\t128,24,8,1\n"
            "input0_ne\t128,24,8,1\n"
            "input1_ne\t1,1,8,1\n"
            "input0_hex\t0x1p+0\ninput1_hex\t0x1p+0\noutput_hex\t0x1p+0\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv.gz"
            with gzip.open(path, "wt") as f:
                f.write(content)
            fields, _ = parse_named_trace(path)
        self.assertEqual(fields["tensor_name"], "Qcur-11")


if __name__ == "__main__":
    unittest.main()
