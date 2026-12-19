"""Deterministic tests for the remaining router input audit."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pytest
from audit_inkling_remaining_router_inputs import audit, summarize_scores


class RouterScoreAuditTests(unittest.TestCase):
    def test_requires_distinct_finite_scores(self) -> None:
        scores = np.tile(np.arange(128, dtype=np.float32), 8)
        summary = summarize_scores(scores)
        self.assertEqual(summary["score_ties"], 0)
        self.assertEqual(summary["minimum_topk_boundary_margin"], 1.0)
        scores[0] = scores[1]
        with self.assertRaisesRegex(ValueError, "tied"):
            summarize_scores(scores)

    def test_rejects_non_finite_scores(self) -> None:
        scores = np.arange(128 * 8, dtype=np.float32)
        scores[0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            summarize_scores(scores)

    def test_boundary_margin_reflects_topk_cutoff(self) -> None:
        scores = np.zeros((8, 128), dtype=np.float32)
        for token in range(8):
            scores[token, :8] = 10.0 + np.arange(8, dtype=np.float32) * 0.01
            scores[token, 8:] = 1.0 + np.arange(120, dtype=np.float32) * 0.001
        summary = summarize_scores(scores)
        self.assertGreater(summary["minimum_topk_boundary_margin"], 8.0)


def test_audit_rejects_missing_trace(tmp_path: Path) -> None:
    """audit raises FileNotFoundError when the trace does not exist."""
    root = tmp_path / "root"
    root.mkdir()
    trace = tmp_path / "nonexistent.json"
    with pytest.raises(FileNotFoundError):
        audit(root, trace)


def test_audit_rejects_wrong_trace_hash(tmp_path: Path) -> None:
    """audit raises ValueError when the trace hash differs."""
    root = tmp_path / "root"
    root.mkdir()
    trace = tmp_path / "trace.json"
    trace.write_text("{}")
    with pytest.raises(ValueError, match=r"P1\.231 top-k trace hash mismatch"):
        audit(root, trace)


if __name__ == "__main__":
    unittest.main()
