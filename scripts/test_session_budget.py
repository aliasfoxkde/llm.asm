#!/usr/bin/env python3
"""Tests for context budget and agent profiles (SA6).

Run: python3 scripts/test_session_budget.py -v
"""

import sys
import unittest

sys.path.insert(0, "scripts")

from session.context_budget import (
    AgentProfile,
    ContextBudget,
    ContextBudgetManager,
    ProfileName,
)


class TestAgentProfile(unittest.TestCase):
    def test_fast_profile(self):
        profile = AgentProfile.fast(context_capacity=4096)
        self.assertEqual(profile.name, ProfileName.FAST)
        self.assertEqual(profile.max_output_tokens, 512)
        self.assertFalse(profile.enable_thinking)
        self.assertFalse(profile.enable_logprobs)
        self.assertEqual(profile.working_context_budget, 3072)  # 4096 - 1024

    def test_quality_profile(self):
        profile = AgentProfile.quality(context_capacity=4096)
        self.assertEqual(profile.name, ProfileName.QUALITY)
        self.assertEqual(profile.max_output_tokens, 2048)
        self.assertTrue(profile.enable_thinking)
        self.assertFalse(profile.enable_logprobs)
        self.assertEqual(profile.working_context_budget, 1536)  # 4096 - 2560

    def test_profile_to_dict(self):
        profile = AgentProfile.fast()
        data = profile.to_dict()
        self.assertEqual(data["name"], "fast")
        self.assertIn("max_output_tokens", data)


class TestContextBudget(unittest.TestCase):
    def test_initial_state(self):
        budget = ContextBudget(
            engine_capacity=4096,
            working_budget=3072,
            output_reserved=512,
        )
        self.assertEqual(budget.used_tokens, 0)
        self.assertEqual(budget.available_tokens, 3072)
        self.assertEqual(budget.utilization(), 0.0)

    def test_used_tokens(self):
        budget = ContextBudget(
            engine_capacity=4096,
            working_budget=3072,
            output_reserved=512,
            system_prefix_tokens=500,
            conversation_tokens=1000,
            compacted_tokens=200,
        )
        self.assertEqual(budget.used_tokens, 1700)
        self.assertEqual(budget.available_tokens, 1372)

    def test_can_fit(self):
        budget = ContextBudget(
            engine_capacity=4096,
            working_budget=3072,
            output_reserved=512,
            system_prefix_tokens=500,
        )
        self.assertTrue(budget.can_fit(1000))
        self.assertFalse(budget.can_fit(3000))

    def test_would_exceed(self):
        budget = ContextBudget(
            engine_capacity=4096,
            working_budget=3072,
            output_reserved=512,
            system_prefix_tokens=2500,
        )
        self.assertTrue(budget.would_exceed(1000))
        self.assertFalse(budget.would_exceed(500))

    def test_utilization(self):
        budget = ContextBudget(
            engine_capacity=4096,
            working_budget=1000,
            output_reserved=512,
            system_prefix_tokens=500,
            conversation_tokens=300,
        )
        self.assertAlmostEqual(budget.utilization(), 0.8)

    def test_to_dict(self):
        budget = ContextBudget(
            engine_capacity=4096,
            working_budget=3072,
            output_reserved=512,
            system_prefix_tokens=500,
        )
        data = budget.to_dict()
        self.assertEqual(data["engine_capacity"], 4096)
        self.assertEqual(data["used_tokens"], 500)
        self.assertIn("utilization", data)


class TestContextBudgetManager(unittest.TestCase):
    def test_initial_state(self):
        profile = AgentProfile.fast(context_capacity=4096)
        manager = ContextBudgetManager(4096, profile)
        self.assertEqual(manager.profile.name, ProfileName.FAST)
        self.assertEqual(manager.budget.working_budget, 3072)

    def test_set_system_prefix(self):
        profile = AgentProfile.fast()
        manager = ContextBudgetManager(4096, profile)
        manager.set_system_prefix_tokens(500)
        self.assertEqual(manager.budget.system_prefix_tokens, 500)
        self.assertEqual(manager.budget.used_tokens, 500)

    def test_add_conversation_tokens(self):
        profile = AgentProfile.fast()
        manager = ContextBudgetManager(4096, profile)
        manager.add_conversation_tokens(100)
        manager.add_conversation_tokens(200)
        self.assertEqual(manager.budget.conversation_tokens, 300)

    def test_set_conversation_tokens(self):
        profile = AgentProfile.fast()
        manager = ContextBudgetManager(4096, profile)
        manager.add_conversation_tokens(100)
        manager.set_conversation_tokens(500)  # Replace
        self.assertEqual(manager.budget.conversation_tokens, 500)

    def test_can_fit(self):
        profile = AgentProfile.fast()
        manager = ContextBudgetManager(4096, profile)
        manager.set_system_prefix_tokens(500)
        self.assertTrue(manager.can_fit(1000))
        self.assertFalse(manager.can_fit(3000))

    def test_needs_compaction(self):
        profile = AgentProfile.fast()
        manager = ContextBudgetManager(4096, profile)
        manager.set_system_prefix_tokens(2800)  # 2800/3072 = 0.91
        self.assertTrue(manager.needs_compaction(threshold=0.9))
        self.assertFalse(manager.needs_compaction(threshold=0.95))

    def test_get_status(self):
        profile = AgentProfile.fast()
        manager = ContextBudgetManager(4096, profile)
        manager.set_system_prefix_tokens(500)
        manager.add_conversation_tokens(1000)
        status = manager.get_status()
        self.assertEqual(status["system_prefix_tokens"], 500)
        self.assertEqual(status["conversation_tokens"], 1000)
        self.assertEqual(status["used_tokens"], 1500)

    def test_effective_budget(self):
        profile = AgentProfile.fast()
        manager = ContextBudgetManager(4096, profile)
        self.assertEqual(manager.budget.effective_budget, 4096 - profile.reserved_output_tokens)

    def test_would_exceed(self):
        profile = AgentProfile.fast()
        manager = ContextBudgetManager(4096, profile)
        manager.set_system_prefix_tokens(2800)
        self.assertTrue(manager.would_exceed(500))
        self.assertFalse(manager.would_exceed(100))

    def test_add_and_set_compacted_tokens(self):
        profile = AgentProfile.fast()
        manager = ContextBudgetManager(4096, profile)
        manager.add_compacted_tokens(100)
        manager.add_compacted_tokens(50)
        self.assertEqual(manager.budget.compacted_tokens, 150)
        manager.set_compacted_tokens(200)
        self.assertEqual(manager.budget.compacted_tokens, 200)

    def test_utilization_zero_budget(self):
        budget = ContextBudget(
            engine_capacity=4096,
            working_budget=0,
            output_reserved=512,
        )
        self.assertEqual(budget.utilization(), 0.0)


if __name__ == "__main__":
    unittest.main()
