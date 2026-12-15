#!/usr/bin/env python3
"""Minimal source-faithful execution plan for Inkling model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self  # type: ignore[attr-defined]


@dataclass(frozen=True)
class OperatorNode:
    """A single operator node in the execution plan."""

    name: str
    operator_type: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    parameters: dict[str, int | float | str]


@dataclass(frozen=True)
class StateTransition:
    """A state transition in the execution plan."""

    from_state: str
    to_state: str
    operator: str


@dataclass(frozen=True)
class LoopVisit:
    """A loop visit in the execution plan."""

    visit_id: int
    physical_layer: int
    pass_index: int
    operators: tuple[str, ...]
    state_transitions: tuple[StateTransition, ...]


class ExecutionPlan:
    """Minimal source-faithful execution plan for Inkling model."""

    def __init__(
        self,
        operators: list[OperatorNode],
        state_transitions: list[StateTransition],
        loop_visits: list[LoopVisit],
    ):
        # Check for duplicate operator names before creating dict
        seen_names: set[str] = set()
        for op in operators:
            if op.name in seen_names:
                raise ValueError(f"duplicate operator name: {op.name}")
            seen_names.add(op.name)

        self.operators = {op.name: op for op in operators}
        self.state_transitions = state_transitions
        self.loop_visits = loop_visits
        self._validated = False

    @classmethod
    def create(
        cls,
        operators: list[OperatorNode],
        state_transitions: list[StateTransition],
        loop_visits: list[LoopVisit],
    ) -> Self:
        """Create an execution plan with validation."""
        plan = cls(operators, state_transitions, loop_visits)
        plan._validate()
        plan._validated = True
        return plan

    def _validate(self) -> None:
        """Validate the execution plan."""
        # Check that all loop visits reference valid operators
        for visit in self.loop_visits:
            for op_name in visit.operators:
                if op_name not in self.operators:
                    raise ValueError(
                        f"loop visit {visit.visit_id} references unknown operator: {op_name}"
                    )

        # Check that all state transitions reference valid operators
        for transition in self.state_transitions:
            if transition.operator not in self.operators:
                raise ValueError(
                    f"state transition references unknown operator: {transition.operator}"
                )

    def get_operator(self, name: str) -> OperatorNode:
        """Get an operator by name."""
        if not self._validated:
            raise ValueError("plan is not validated")
        if name not in self.operators:
            raise ValueError(f"unknown operator: {name}")
        return self.operators[name]

    def get_loop_visit(self, visit_id: int) -> LoopVisit:
        """Get a loop visit by ID."""
        if not self._validated:
            raise ValueError("plan is not validated")
        for visit in self.loop_visits:
            if visit.visit_id == visit_id:
                return visit
        raise ValueError(f"unknown loop visit: {visit_id}")

    def list_operators(self) -> list[str]:
        """List all operator names."""
        if not self._validated:
            raise ValueError("plan is not validated")
        return sorted(self.operators.keys())

    def list_loop_visits(self) -> list[int]:
        """List all loop visit IDs."""
        if not self._validated:
            raise ValueError("plan is not validated")
        return sorted(visit.visit_id for visit in self.loop_visits)
