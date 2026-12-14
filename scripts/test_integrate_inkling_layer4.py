#!/usr/bin/env python3
"""Deterministic tests for the minimal layer integration proof-of-concept."""

from __future__ import annotations

import unittest

from integrate_inkling_layer4 import build_layer4_plan, build_layer4_required_roles


class Layer4IntegrationTest(unittest.TestCase):
    def test_build_layer4_plan_creates_valid_plan(self) -> None:
        plan = build_layer4_plan()
        self.assertTrue(plan._validated)
        self.assertEqual(len(plan.list_operators()), 14)
        self.assertEqual(len(plan.list_loop_visits()), 1)

    def test_build_layer4_required_roles_creates_roles(self) -> None:
        roles = build_layer4_required_roles()
        self.assertEqual(len(roles), 5)
        self.assertEqual(roles[0].name, "blk.4.attn_k_conv.weight")
        self.assertEqual(roles[0].role, "kv_conv_k")

    def test_plan_operators_include_all_required(self) -> None:
        plan = build_layer4_plan()
        operators = plan.list_operators()
        self.assertIn("kv_conv_k", operators)
        self.assertIn("kv_conv_v", operators)
        self.assertIn("k_clipping", operators)
        self.assertIn("v_rmsnorm", operators)
        self.assertIn("relative_logits", operators)
        self.assertIn("bf16_projections", operators)
        self.assertIn("flash_attention", operators)
        self.assertIn("attn_gate", operators)
        self.assertIn("output_projection", operators)
        self.assertIn("post_conv", operators)
        self.assertIn("ffn_input_join", operators)
        self.assertIn("ffn_mix", operators)
        self.assertIn("moe_router", operators)
        self.assertIn("expert_ffn", operators)

    def test_plan_loop_visit_includes_all_operators(self) -> None:
        plan = build_layer4_plan()
        visit = plan.get_loop_visit(0)
        self.assertEqual(visit.physical_layer, 4)
        self.assertEqual(visit.pass_index, 0)
        self.assertEqual(len(visit.operators), 14)


if __name__ == "__main__":
    unittest.main()
