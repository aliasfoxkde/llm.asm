"""Deterministic tests for the remaining router input audit."""

from __future__ import annotations

import unittest

import numpy as np
from audit_inkling_remaining_router_inputs import summarize_scores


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


if __name__ == "__main__":
    unittest.main()
