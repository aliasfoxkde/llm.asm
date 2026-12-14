#!/usr/bin/env python3
"""Deterministic tests for the minimal source-faithful execution plan."""

from __future__ import annotations

import unittest

from execution_plan import ExecutionPlan, LoopVisit, OperatorNode, StateTransition


def fixture_plan() -> ExecutionPlan:
    """Build a minimal execution plan fixture."""
    operators = [
        OperatorNode(
            name="attention_q",
            operator_type="matmul",
            inputs=("input",),
            outputs=("q",),
            parameters={"dim": 256},
        ),
        OperatorNode(
            name="attention_k",
            operator_type="matmul",
            inputs=("input",),
            outputs=("k",),
            parameters={"dim": 256},
        ),
        OperatorNode(
            name="attention_v",
            operator_type="matmul",
            inputs=("input",),
            outputs=("v",),
            parameters={"dim": 256},
        ),
    ]
    state_transitions = [
        StateTransition(
            from_state="input",
            to_state="q",
            operator="attention_q",
        ),
    ]
    loop_visits = [
        LoopVisit(
            visit_id=0,
            physical_layer=1,
            pass_index=0,
            operators=("attention_q", "attention_k", "attention_v"),
            state_transitions=(),
        ),
    ]
    return ExecutionPlan.create(operators, state_transitions, loop_visits)


class ExecutionPlanTest(unittest.TestCase):
    def test_valid_plan_creates(self) -> None:
        plan = fixture_plan()
        self.assertTrue(plan._validated)

    def test_duplicate_operator_rejects(self) -> None:
        operators = [
            OperatorNode(
                name="op1",
                operator_type="matmul",
                inputs=("input",),
                outputs=("output",),
                parameters={},
            ),
            OperatorNode(
                name="op1",  # Duplicate name
                operator_type="matmul",
                inputs=("input",),
                outputs=("output",),
                parameters={},
            ),
        ]
        with self.assertRaisesRegex(ValueError, "duplicate operator name"):
            ExecutionPlan.create(operators, [], [])

    def test_unknown_operator_in_loop_visit_rejects(self) -> None:
        operators = [
            OperatorNode(
                name="op1",
                operator_type="matmul",
                inputs=("input",),
                outputs=("output",),
                parameters={},
            ),
        ]
        loop_visits = [
            LoopVisit(
                visit_id=0,
                physical_layer=1,
                pass_index=0,
                operators=("unknown_op",),  # Unknown operator
                state_transitions=(),
            ),
        ]
        with self.assertRaisesRegex(ValueError, "references unknown operator"):
            ExecutionPlan.create(operators, [], loop_visits)

    def test_unknown_operator_in_state_transition_rejects(self) -> None:
        operators = [
            OperatorNode(
                name="op1",
                operator_type="matmul",
                inputs=("input",),
                outputs=("output",),
                parameters={},
            ),
        ]
        state_transitions = [
            StateTransition(
                from_state="input",
                to_state="output",
                operator="unknown_op",  # Unknown operator
            ),
        ]
        with self.assertRaisesRegex(ValueError, "references unknown operator"):
            ExecutionPlan.create(operators, state_transitions, [])

    def test_get_operator_returns_node(self) -> None:
        plan = fixture_plan()
        op = plan.get_operator("attention_q")
        self.assertEqual(op.name, "attention_q")
        self.assertEqual(op.operator_type, "matmul")

    def test_unknown_operator_rejects(self) -> None:
        plan = fixture_plan()
        with self.assertRaisesRegex(ValueError, "unknown operator"):
            plan.get_operator("unknown")

    def test_get_loop_visit_returns_visit(self) -> None:
        plan = fixture_plan()
        visit = plan.get_loop_visit(0)
        self.assertEqual(visit.visit_id, 0)
        self.assertEqual(visit.physical_layer, 1)

    def test_unknown_loop_visit_rejects(self) -> None:
        plan = fixture_plan()
        with self.assertRaisesRegex(ValueError, "unknown loop visit"):
            plan.get_loop_visit(999)

    def test_list_operators_returns_sorted_names(self) -> None:
        plan = fixture_plan()
        names = plan.list_operators()
        self.assertEqual(names, ["attention_k", "attention_q", "attention_v"])

    def test_list_loop_visits_returns_sorted_ids(self) -> None:
        plan = fixture_plan()
        ids = plan.list_loop_visits()
        self.assertEqual(ids, [0])


if __name__ == "__main__":
    unittest.main()
