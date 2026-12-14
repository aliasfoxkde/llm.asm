#!/usr/bin/env python3
"""Deterministic tests for the multi-layer executor extension."""

from __future__ import annotations

import unittest

from extend_inkling_executor import build_layer_configs, build_layer_plan


class MultiLayerExecutorTest(unittest.TestCase):
    def test_build_layer_configs_creates_24_layers(self) -> None:
        configs = build_layer_configs()
        self.assertEqual(len(configs), 24)
        self.assertEqual(configs[0].physical_layer, 0)
        self.assertEqual(configs[23].physical_layer, 23)

    def test_loop_layers_identified_correctly(self) -> None:
        configs = build_layer_configs()
        loop_layers = [c for c in configs if c.in_loop]
        self.assertEqual(len(loop_layers), 12)  # Layers 6-17
        self.assertEqual(loop_layers[0].physical_layer, 6)
        self.assertEqual(loop_layers[-1].physical_layer, 17)

    def test_non_loop_layers_identified_correctly(self) -> None:
        configs = build_layer_configs()
        non_loop_layers = [c for c in configs if not c.in_loop]
        self.assertEqual(len(non_loop_layers), 12)  # Layers 0-5 and 18-23

    def test_build_layer_plan_creates_valid_plan(self) -> None:
        config = build_layer_configs()[4]  # Layer 4
        plan = build_layer_plan(config)
        self.assertTrue(plan._validated)
        self.assertEqual(len(plan.list_operators()), 14)
        self.assertEqual(len(plan.list_loop_visits()), 1)

    def test_all_layers_have_same_operator_count(self) -> None:
        configs = build_layer_configs()
        plans = [build_layer_plan(c) for c in configs]
        operator_counts = [len(plan.list_operators()) for plan in plans]
        self.assertTrue(all(count == operator_counts[0] for count in operator_counts))

    def test_layer_plan_operators_include_layer_prefix(self) -> None:
        config = build_layer_configs()[4]  # Layer 4
        plan = build_layer_plan(config)
        operators = plan.list_operators()
        self.assertTrue(all(op.startswith("blk.4.") for op in operators))

    def test_layer_plan_visit_id_matches_physical_layer(self) -> None:
        config = build_layer_configs()[4]  # Layer 4
        plan = build_layer_plan(config)
        visit = plan.get_loop_visit(4)
        self.assertEqual(visit.visit_id, 4)
        self.assertEqual(visit.physical_layer, 4)


if __name__ == "__main__":
    unittest.main()
