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


def test_context_budget_used_and_effective() -> None:
    """ContextBudget used_tokens/effective_budget compute correctly."""
    budget = ContextBudget(
        engine_capacity=4096,
        working_budget=3000,
        output_reserved=500,
        system_prefix_tokens=100,
        conversation_tokens=200,
        compacted_tokens=50,
    )
    assert budget.used_tokens == 350
    assert budget.available_tokens == 2650
    assert budget.effective_budget == 3596


def test_context_budget_can_fit_and_exceed() -> None:
    """ContextBudget can_fit/would_exceed respect the working budget."""
    budget = ContextBudget(
        engine_capacity=4096,
        working_budget=100,
        output_reserved=0,
        conversation_tokens=80,
    )
    assert budget.can_fit(20) is True
    assert budget.would_exceed(20) is False
    assert budget.can_fit(21) is False
    assert budget.would_exceed(21) is True


def test_context_budget_utilization() -> None:
    """ContextBudget utilization handles zero budget and normal cases."""
    zero = ContextBudget(engine_capacity=100, working_budget=0, output_reserved=0)
    assert zero.utilization() == 0.0

    budget = ContextBudget(
        engine_capacity=100, working_budget=200, output_reserved=0, conversation_tokens=100
    )
    assert budget.utilization() == 0.5


def test_context_budget_manager_tracking() -> None:
    """ContextBudgetManager tracks prefix/conversation/compacted tokens."""
    profile = AgentProfile.fast(context_capacity=4096)
    manager = ContextBudgetManager(engine_capacity=4096, profile=profile)

    manager.set_system_prefix_tokens(100)
    manager.add_conversation_tokens(50)
    manager.add_conversation_tokens(50)
    assert manager.budget.system_prefix_tokens == 100
    assert manager.budget.conversation_tokens == 100

    manager.set_conversation_tokens(200)
    assert manager.budget.conversation_tokens == 200

    manager.add_compacted_tokens(30)
    manager.set_compacted_tokens(10)
    assert manager.budget.compacted_tokens == 10

    assert manager.profile is profile


def test_context_budget_manager_fit_and_compaction() -> None:
    """ContextBudgetManager can_fit/would_exceed/needs_compaction/get_status work."""
    # fast profile: working budget = capacity - reserved(512) - overhead(512)
    profile = AgentProfile.fast(context_capacity=4096)
    manager = ContextBudgetManager(engine_capacity=4096, profile=profile)
    manager.set_system_prefix_tokens(3000)  # working budget is 3072

    assert manager.can_fit(50) is True
    assert manager.would_exceed(200) is True
    assert manager.needs_compaction(threshold=0.8) is True
    assert manager.needs_compaction(threshold=0.99) is False

    status = manager.get_status()
    assert status["system_prefix_tokens"] == 3000
    assert status["used_tokens"] == 3000
