#!/usr/bin/env python3
"""Deterministic tests for Inkling pass-message and controller equations."""

from __future__ import annotations

import unittest

from inkling_control_reference import controller, depth_message, pass_seed, previous_pass_bank


class InklingControlReferenceTest(unittest.TestCase):
    def test_each_pass_restarts_from_saved_prelude_output(self) -> None:
        prelude = [1.25, -0.5, 3.0]
        seeds = [pass_seed(prelude, index, 3) for index in range(3)]
        self.assertEqual(seeds, [prelude, prelude, prelude])
        self.assertIsNot(seeds[0], seeds[1])

    def test_previous_pass_bank_skips_first_core_block_and_keeps_output(self) -> None:
        bank, output = previous_pass_bank([[1, 2], [3, 4], [5, 6]], [7, 8])
        self.assertEqual(bank, [[3, 4], [5, 6]])
        self.assertEqual(output, [7, 8])

    def test_depth_message_matches_fixed_attention_vector(self) -> None:
        result = depth_message([[1.0, 0.0], [0.0, 1.0]], [1.0, 0.0])
        self.assertAlmostEqual(result[0], 1.0338716448657128, places=14)
        self.assertAlmostEqual(result[1], 0.38034050329594093, places=14)

    def test_rank_gate_controller_matches_fixed_vector(self) -> None:
        result = controller(
            [1.0, -1.0], [0.5, 2.0],
            [[0.2, -0.1, 0.3, 0.4]],
            [[0.5], [-0.25]],
            [[0.1], [0.2]],
        )
        self.assertAlmostEqual(result[0], 1.1265726461736458, places=14)
        self.assertAlmostEqual(result[1], -1.278993950434046, places=14)

    def test_bad_shapes_and_pass_indices_fail_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "pass index"):
            pass_seed([1.0], 3, 3)
        with self.assertRaisesRegex(ValueError, "same nonzero width"):
            depth_message([[1.0]], [1.0, 2.0])
        with self.assertRaisesRegex(ValueError, "matrix dimensions"):
            controller([1.0], [2.0], [[1.0]], [[1.0]], [[1.0]])


if __name__ == "__main__":
    unittest.main()
