"""Tests for session context_budget module."""

from __future__ import annotations

from session.context_budget import (
    AgentProfile,
    ContextBudget,
    ContextBudgetManager,
    ProfileName,
)


def test_profile_name_enum() -> None:
    """ProfileName enum has expected values."""
    assert ProfileName.FAST.value == "fast"
    assert ProfileName.QUALITY.value == "quality"


def test_agent_profile_fast() -> None:
    """AgentProfile.fast() creates fast profile."""
    profile = AgentProfile.fast(context_capacity=4096)
    assert profile.name == ProfileName.FAST
    assert profile.max_output_tokens > 0
    assert profile.temperature >= 0.0
    assert profile.top_p > 0.0
    assert not profile.enable_thinking
    assert profile.working_context_budget > 0
    assert profile.reserved_output_tokens > 0


def test_agent_profile_quality() -> None:
    """AgentProfile.quality() creates quality profile."""
    profile = AgentProfile.quality(context_capacity=4096)
    assert profile.name == ProfileName.QUALITY
    assert profile.max_output_tokens > 0
    assert profile.temperature >= 0.0
    assert profile.top_p > 0.0
    assert profile.enable_thinking
    assert profile.working_context_budget > 0
    assert profile.reserved_output_tokens > 0


def test_agent_profile_to_dict() -> None:
    """AgentProfile.to_dict() produces dictionary."""
    profile = AgentProfile.fast(context_capacity=4096)
    d = profile.to_dict()
    assert isinstance(d, dict)
    assert "name" in d
    assert "max_output_tokens" in d
    assert "temperature" in d


def test_context_budget_initialization() -> None:
    """ContextBudget initializes with expected fields."""
    budget = ContextBudget(
        engine_capacity=4096,
        working_budget=3000,
        output_reserved=200,
        system_prefix_tokens=100,
    )
    assert budget.engine_capacity == 4096
    assert budget.working_budget == 3000
    assert budget.output_reserved == 200
    assert budget.system_prefix_tokens == 100


def test_context_budget_available_tokens() -> None:
    """ContextBudget calculates available tokens correctly."""
    budget = ContextBudget(
        engine_capacity=4096,
        working_budget=3000,
        output_reserved=200,
        system_prefix_tokens=100,
    )
    available = budget.available_tokens
    # available = working_budget - system_prefix_tokens - conversation_tokens - compacted_tokens
    expected = 3000 - 100 - 0 - 0
    assert available == expected


def test_context_budget_to_dict() -> None:
    """ContextBudget.to_dict() produces dictionary."""
    budget = ContextBudget(
        engine_capacity=4096,
        working_budget=3000,
        output_reserved=200,
        system_prefix_tokens=100,
    )
    d = budget.to_dict()
    assert isinstance(d, dict)
    assert "engine_capacity" in d
    assert "system_prefix_tokens" in d


def test_context_budget_manager_initialization() -> None:
    """ContextBudgetManager initializes with profile."""
    profile = AgentProfile.fast(context_capacity=4096)
    manager = ContextBudgetManager(engine_capacity=4096, profile=profile)
    assert manager.profile == profile


def test_context_budget_manager_budget_property() -> None:
    """ContextBudgetManager.budget property returns ContextBudget."""
    profile = AgentProfile.fast(context_capacity=4096)
    manager = ContextBudgetManager(engine_capacity=4096, profile=profile)
    budget = manager.budget
    assert isinstance(budget, ContextBudget)
