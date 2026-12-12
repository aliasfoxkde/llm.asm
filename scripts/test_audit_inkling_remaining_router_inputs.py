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


if __name__ == "__main__":
    unittest.main()
