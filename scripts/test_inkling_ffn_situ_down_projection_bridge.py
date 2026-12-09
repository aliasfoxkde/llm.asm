#!/usr/bin/env python3
"""Tests for exact cross-capture SITU and down-projection bridges."""

from __future__ import annotations

import unittest

import numpy as np
from verify_inkling_ffn_situ_down_projection_bridge import (
    EMBEDDING,
    TOKENS,
    TOP_K,
    WIDTH,
    validate_visit,
)


def fixture() -> tuple[np.ndarray, ...]:
    situ = np.linspace(-1, 1, TOKENS * TOP_K * WIDTH, dtype=np.float32)
    ids = np.arange(TOKENS * TOP_K, dtype=np.int32) % 128
    down = np.linspace(-2, 2, TOKENS * TOP_K * EMBEDDING, dtype=np.float32)
    return situ, ids, down


class SituDownProjectionBridgeTest(unittest.TestCase):
    def test_accepts_all_exact_bridges(self) -> None:
        situ, ids, down = fixture()
        result = validate_visit(
            situ, situ.copy(), ids, ids.copy(), down, down.copy(), down.copy()
        )
        self.assertTrue(result["situ_to_iq4_nl_input_bitwise"])
        self.assertTrue(result["topk_expert_ids_bitwise"])
        self.assertTrue(result["down_output_to_iq4_nl_reference_bitwise"])
        self.assertTrue(result["down_output_to_p1_234_capture_bitwise"])

    def test_rejects_situ_input_mutation(self) -> None:
        situ, ids, down = fixture()
        altered = situ.copy()
        altered[0] += np.float32(0.01)
        with self.assertRaisesRegex(AssertionError, "SITU output"):
            validate_visit(situ, altered, ids, ids, down, down, down)

    def test_rejects_expert_id_mutation(self) -> None:
        situ, ids, down = fixture()
        altered = ids.copy()
        altered[0] += 1
        with self.assertRaisesRegex(AssertionError, "expert IDs"):
            validate_visit(situ, situ, ids, altered, down, down, down)

    def test_rejects_down_projection_mutation(self) -> None:
        situ, ids, down = fixture()
        altered = down.copy()
        altered[0] += np.float32(0.01)
        with self.assertRaisesRegex(AssertionError, "route projection"):
            validate_visit(situ, situ, ids, ids, down, altered, down)

    def test_rejects_prior_down_capture_mutation(self) -> None:
        situ, ids, down = fixture()
        altered = down.copy()
        altered[0] += np.float32(0.01)
        with self.assertRaisesRegex(AssertionError, "P1.234"):
            validate_visit(situ, situ, ids, ids, down, down, altered)


if __name__ == "__main__":
    unittest.main()
