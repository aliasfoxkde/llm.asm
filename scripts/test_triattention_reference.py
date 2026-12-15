from __future__ import annotations

import unittest
from typing import Any

import numpy as np

try:
    from .triattention_reference import (
        aggregate_gqa_scores,
        compact_kv_reference,
        score_query_heads,
        select_keep_indices,
    )
except ImportError:
    # Also support direct execution: python scripts/test_triattention_reference.py
    from triattention_reference import (
        aggregate_gqa_scores,
        compact_kv_reference,
        score_query_heads,
        select_keep_indices,
    )


class TriAttentionReferenceTests(unittest.TestCase):
    rng: Any

    def setUp(self):
        self.rng = np.random.default_rng(20261208)

    @staticmethod
    def rotate_complex(real, imag, omega, position):
        phase = position * omega
        c, s = np.cos(phase), np.sin(phase)
        return real * c - imag * s, real * s + imag * c

    def test_trigonometric_score_matches_direct_rope_dot(self):
        # One query head/KV head, Q center is exact (norm correction = 0).
        q_r = self.rng.normal(size=(1, 4))
        q_i = self.rng.normal(size=(1, 4))
        k_r = self.rng.normal(size=(1, 7, 4))
        k_i = self.rng.normal(size=(1, 7, 4))
        omega = np.array([1.0, 0.25, 0.0625, 0.015625])
        position = 37
        keys_rot_r = np.empty_like(k_r)
        keys_rot_i = np.empty_like(k_i)
        for p in range(k_r.shape[1]):
            keys_rot_r[:, p], keys_rot_i[:, p] = self.rotate_complex(k_r[:, p], k_i[:, p], omega, p)
        keys_half = np.concatenate((keys_rot_r, keys_rot_i), axis=-1)
        q_abs = np.sqrt(q_r * q_r + q_i * q_i)
        offsets = (1, 4, 16)
        actual = score_query_heads(
            keys_half,
            q_r,
            q_i,
            q_abs,
            omega,
            absolute_position=position,
            offsets=offsets,
            freq_scale=1.0,
        )[0, 0]
        direct_by_offset = []
        for delta in offsets:
            q_rot_r, q_rot_i = self.rotate_complex(q_r, q_i, omega, position + delta)
            direct = np.sum(
                q_rot_r[:, None, :] * keys_rot_r + q_rot_i[:, None, :] * keys_rot_i,
                axis=-1,
            )[0]
            direct_by_offset.append(direct)
        expected = np.mean(np.stack(direct_by_offset), axis=0)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_half_and_interleaved_layouts_are_equivalent(self):
        qr = self.rng.normal(size=(2, 3))
        qi = self.rng.normal(size=(2, 3))
        qabs = np.sqrt(qr * qr + qi * qi) + 0.2
        kr = self.rng.normal(size=(1, 5, 3))
        ki = self.rng.normal(size=(1, 5, 3))
        half = np.concatenate((kr, ki), axis=-1)
        interleaved = np.stack((kr, ki), axis=-1).reshape(1, 5, 6)
        omega = np.array([1.0, 0.1, 0.01])
        a = score_query_heads(
            half,
            qr,
            qi,
            qabs,
            omega,
            absolute_position=9,
            offsets=(1, 2),
            rope_style="half",
        )
        b = score_query_heads(
            interleaved,
            qr,
            qi,
            qabs,
            omega,
            absolute_position=9,
            offsets=(1, 2),
            rope_style="interleaved",
        )
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)

    def test_gqa_normalize_then_max_preserves_one_head_preference(self):
        # Two KV heads, each shared by two query heads. Distinct query heads
        # prefer different keys; each KV head must retain the strongest choice.
        raw = np.array(
            [
                [[9, 2, 1, 0], [0, 1, 2, 3]],
                [[0, 0, 10, 0], [3, 2, 1, 0]],
                [[1, 4, 2, 0], [0, 0, 10, 0]],
                [[0, 3, 1, 2], [0, 10, 0, 0]],
            ],
            dtype=np.float64,
        )
        result = aggregate_gqa_scores(raw, num_kv_heads=2, aggregation="max")
        self.assertEqual(int(np.argmax(result[0])), 2)
        self.assertEqual(int(np.argmax(result[1])), 1)

    def test_selection_protects_prefix_and_recent_window_deterministically(self):
        scores = np.array([[0, 0, 10, 9, 8, 7, 6, 5]], dtype=np.float64)
        keep_a = select_keep_indices(scores, budget=5, protected_prefix=1, window_size=2)
        keep_b = select_keep_indices(scores, budget=5, protected_prefix=1, window_size=2)
        np.testing.assert_array_equal(keep_a, keep_b)
        self.assertEqual(keep_a.tolist(), [[0, 2, 3, 6, 7]])

    def test_compaction_keeps_absolute_position_map(self):
        keys = self.rng.normal(size=(2, 8, 4))
        values = self.rng.normal(size=(2, 8, 4))
        positions = np.array([0, 1, 2, 4, 5, 7, 8, 9])
        compacted = compact_kv_reference(
            keys,
            values,
            np.array([0, 3, 6, 7]),
            absolute_positions=positions,
        )
        np.testing.assert_array_equal(compacted.absolute_positions, [0, 4, 8, 9])
        np.testing.assert_array_equal(compacted.keys, keys[:, [0, 3, 6, 7], :])
        np.testing.assert_array_equal(compacted.values, values[:, [0, 3, 6, 7], :])

    def test_invalid_shapes_and_protection_budget_fail_closed(self):
        with self.assertRaises(ValueError):
            score_query_heads(
                np.zeros((1, 3, 5)),
                np.zeros((1, 2)),
                np.zeros((1, 2)),
                np.zeros((1, 2)),
                np.ones(2),
                absolute_position=0,
            )
        with self.assertRaises(ValueError):
            select_keep_indices(np.zeros(10), budget=3, protected_prefix=2, window_size=2)
        with self.assertRaises(ValueError):
            aggregate_gqa_scores(np.zeros((3, 2, 5)), num_kv_heads=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
