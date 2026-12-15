#!/usr/bin/env python3
"""Tests for fail-closed validation of captured Inkling MoE top-k selections."""

from __future__ import annotations

import unittest
from typing import Any

import numpy as np
from verify_inkling_ffn_router_topk_capture import validate_ids


class RouterTopKCaptureTest(unittest.TestCase):
    scores: Any
    selected: Any

    def setUp(self) -> None:
        self.scores = np.tile(np.arange(128, dtype=np.float32), (8, 1))
        self.selected = np.tile(np.arange(127, 119, -1, dtype=np.int32), (8, 1))

    def test_accepts_ordered_top_k_and_reports_margin(self) -> None:
        result = validate_ids(self.scores, self.selected)
        self.assertEqual(result["tokens"], 8)
        self.assertEqual(result["experts"], 128)
        self.assertEqual(result["top_k"], 8)
        self.assertEqual(result["minimum_selected_vs_unselected_margin"], 1.0)

    def test_accepts_arbitrary_choice_at_equal_score_boundary(self) -> None:
        scores = np.zeros((8, 128), dtype=np.float32)
        selected = np.tile(np.arange(8, dtype=np.int32), (8, 1))
        validate_ids(scores, selected)

    def test_rejects_duplicate_or_out_of_range_indices(self) -> None:
        selected = self.selected.copy()
        selected[0, 0] = selected[0, 1]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_ids(self.scores, selected)
        selected = self.selected.copy()
        selected[0, 0] = 128
        with self.assertRaisesRegex(ValueError, "out of range"):
            validate_ids(self.scores, selected)

    def test_rejects_misordered_or_non_top_k_indices(self) -> None:
        selected = self.selected.copy()
        selected[0, [0, 1]] = selected[0, [1, 0]]
        with self.assertRaisesRegex(ValueError, "not descending"):
            validate_ids(self.scores, selected)
        selected = self.selected.copy()
        selected[0, -1] = 0
        with self.assertRaisesRegex(ValueError, "not a valid top"):
            validate_ids(self.scores, selected)

    def test_rejects_nonfinite_scores(self) -> None:
        scores = self.scores.copy()
        scores[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            validate_ids(scores, self.selected)


if __name__ == "__main__":
    unittest.main()
