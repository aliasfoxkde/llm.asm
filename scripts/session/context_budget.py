"""Context budget accounting and agent profiles for SA6.

Separates:
1. Engine hard context capacity
2. Session working-context budget
3. Reserved generation/output tokens
4. Stable system and tool-definition prefix
5. Recent conversation history
6. Compacted durable context
7. Externally stored project knowledge

Defines profiles:
- Fast: minimal context, no thinking, bounded output
- Quality: more context, reasoning when warranted
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class ProfileName(Enum):
    FAST = "fast"
    QUALITY = "quality"


@dataclass(frozen=True)
class AgentProfile:
    """Immutable agent profile configuration."""
    name: ProfileName
    max_output_tokens: int
    temperature: float
    top_p: float
    enable_thinking: bool
    enable_logprobs: bool
    working_context_budget: int  # Soft limit for conversation context
    reserved_output_tokens: int  # Tokens reserved for generation

    @staticmethod
    def fast(context_capacity: int = 4096) -> "AgentProfile":
        """Fast profile: minimal context, no thinking, bounded output."""
        return AgentProfile(
            name=ProfileName.FAST,
            max_output_tokens=512,
            temperature=0.7,
            top_p=0.8,
            enable_thinking=False,
            enable_logprobs=False,
            working_context_budget=context_capacity - 1024,  # Reserve 1K for output
            reserved_output_tokens=512,
        )

    @staticmethod
    def quality(context_capacity: int = 4096) -> "AgentProfile":
        """Quality profile: more context, reasoning enabled."""
        return AgentProfile(
            name=ProfileName.QUALITY,
            max_output_tokens=2048,
            temperature=0.8,
            top_p=0.95,
            enable_thinking=True,
            enable_logprobs=False,
            working_context_budget=context_capacity - 2560,  # Reserve 2.5K for output+thinking
            reserved_output_tokens=2048,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name.value,
            "max_output_tokens": self.max_output_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "enable_thinking": self.enable_thinking,
            "enable_logprobs": self.enable_logprobs,
            "working_context_budget": self.working_context_budget,
            "reserved_output_tokens": self.reserved_output_tokens,
        }


@dataclass
class ContextBudget:
    """Tracks context usage against budget.

    Categories:
    - system_prefix: Stable system instructions and tool definitions
    - conversation: Recent conversation history
    - compacted: Compacted durable context
    - output_reserved: Tokens reserved for generation output
    """
    engine_capacity: int
    working_budget: int
    output_reserved: int

    system_prefix_tokens: int = 0
    conversation_tokens: int = 0
    compacted_tokens: int = 0

    @property
    def used_tokens(self) -> int:
        """Total tokens used in working context."""
        return self.system_prefix_tokens + self.conversation_tokens + self.compacted_tokens

    @property
    def available_tokens(self) -> int:
        """Tokens available before hitting working budget."""
        return self.working_budget - self.used_tokens

    @property
    def effective_budget(self) -> int:
        """Effective budget accounting for output reservation."""
        return self.engine_capacity - self.output_reserved

    def can_fit(self, additional_tokens: int) -> bool:
        """Check if additional tokens fit within working budget."""
        return self.used_tokens + additional_tokens <= self.working_budget

    def would_exceed(self, additional_tokens: int) -> bool:
        """Check if additional tokens would exceed working budget."""
        return not self.can_fit(additional_tokens)

    def utilization(self) -> float:
        """Budget utilization as fraction (0.0 to 1.0+)."""
        if self.working_budget == 0:
            return 0.0
        return self.used_tokens / self.working_budget

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine_capacity": self.engine_capacity,
            "working_budget": self.working_budget,
            "output_reserved": self.output_reserved,
            "system_prefix_tokens": self.system_prefix_tokens,
            "conversation_tokens": self.conversation_tokens,
            "compacted_tokens": self.compacted_tokens,
            "used_tokens": self.used_tokens,
            "available_tokens": self.available_tokens,
            "utilization": self.utilization(),
        }


class ContextBudgetManager:
    """Manages context budget accounting for a session.

    Tracks token usage across categories and enforces working budget.
    Provides compaction suggestions when budget is exceeded.
    """

    def __init__(
        self,
        engine_capacity: int,
        profile: AgentProfile,
    ):
        self._engine_capacity = engine_capacity
        self._profile = profile
        self._budget = ContextBudget(
            engine_capacity=engine_capacity,
            working_budget=profile.working_context_budget,
            output_reserved=profile.reserved_output_tokens,
        )

    @property
    def profile(self) -> AgentProfile:
        return self._profile

    @property
    def budget(self) -> ContextBudget:
        return self._budget

    def set_system_prefix_tokens(self, tokens: int) -> None:
        """Set the token count for stable system prefix."""
        self._budget.system_prefix_tokens = tokens

    def add_conversation_tokens(self, tokens: int) -> None:
        """Add tokens from conversation history."""
        self._budget.conversation_tokens += tokens

    def set_conversation_tokens(self, tokens: int) -> None:
        """Set conversation token count (replaces previous)."""
        self._budget.conversation_tokens = tokens

    def add_compacted_tokens(self, tokens: int) -> None:
        """Add tokens from compacted context."""
        self._budget.compacted_tokens += tokens

    def set_compacted_tokens(self, tokens: int) -> None:
        """Set compacted token count (replaces previous)."""
        self._budget.compacted_tokens = tokens

    def can_fit(self, additional_tokens: int) -> bool:
        """Check if additional tokens fit within working budget."""
        return self._budget.can_fit(additional_tokens)

    def would_exceed(self, additional_tokens: int) -> bool:
        """Check if additional tokens would exceed working budget."""
        return self._budget.would_exceed(additional_tokens)

    def utilization(self) -> float:
        """Budget utilization as fraction."""
        return self._budget.utilization()

    def needs_compaction(self, threshold: float = 0.9) -> bool:
        """Check if context needs compaction (utilization > threshold)."""
        return self.utilization() > threshold

    def get_status(self) -> dict[str, Any]:
        """Get budget status for monitoring."""
        return self._budget.to_dict()