#!/usr/bin/env python3
"""Tests for merged gate/up layout and the staged SITU reference."""

from __future__ import annotations

import unittest

import numpy as np
from verify_inkling_ffn_situ_capture import (
    EXPERTS,
    GATE_UP_WIDTH,
    TOKENS,
    situations,
    validate_visit,
)


def make_roles(slot: str) -> dict[str, dict]:
    merged = np.linspace(-2.0, 2.0, TOKENS * EXPERTS * 2 * GATE_UP_WIDTH, dtype=np.float32)
    matrix = merged.reshape(TOKENS, EXPERTS, 2 * GATE_UP_WIDTH)
    gate = matrix[:, :, :GATE_UP_WIDTH].reshape(-1).copy()
    up = matrix[:, :, GATE_UP_WIDTH:].reshape(-1).copy()
    output = situations(gate, up)
    contracts = {
        "merged_gate_up": ("MUL_MAT_ID", "2304,8,8,1", merged),
        "gate_view": ("VIEW", "1152,8,8,1", gate),
        "up_view": ("VIEW", "1152,8,8,1", up),
        "situ_output": ("MUL", "1152,8,8,1", output),
        "down_projection": ("MUL_MAT_ID", "2304,8,8,1", np.zeros_like(merged)),
    }
    names = {
        "merged_gate_up": f"ffn_moe_gate_up-{slot}",
        "gate_view": f"ffn_moe_gate-{slot}",
        "up_view": f"ffn_moe_up-{slot}",
        "situ_output": f"ffn_moe_situ-{slot}",
        "down_projection": f"ffn_moe_down-{slot}",
    }
    return {
        role: {
            "meta": {"node_name": names[role], "op": op, "type": "f32", "shape": shape},
            "values": values,
        }
        for role, (op, shape, values) in contracts.items()
    }


class SituCaptureTest(unittest.TestCase):
    def test_accepts_bitwise_merged_split_and_reference_situ(self) -> None:
        result = validate_visit("11", make_roles("11"))
        self.assertTrue(result["merged_gate_up_split_bitwise"])
        self.assertLessEqual(result["situ_formula_max_abs_error"], 2e-6)

    def test_rejects_split_view_mutation(self) -> None:
        roles = make_roles("29")
        roles["up_view"]["values"] = roles["up_view"]["values"].copy()
        roles["up_view"]["values"][0] += np.float32(0.1)
        with self.assertRaisesRegex(AssertionError, "split views"):
            validate_visit("29", roles)

    def test_rejects_situ_arithmetic_mutation(self) -> None:
        roles = make_roles("41")
        roles["situ_output"]["values"] = roles["situ_output"]["values"].copy()
        roles["situ_output"]["values"][0] += np.float32(0.01)
        with self.assertRaisesRegex(AssertionError, "SITU arithmetic"):
            validate_visit("41", roles)

    def test_rejects_nonfinite_situ_values(self) -> None:
        roles = make_roles("11")
        roles["situ_output"]["values"] = roles["situ_output"]["values"].copy()
        roles["situ_output"]["values"][-1] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            validate_visit("11", roles)


if __name__ == "__main__":
    unittest.main()
