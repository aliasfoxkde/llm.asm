import unittest

import numpy as np
from verify_inkling_ffn_situ_down_projection_bridge import (
    EMBEDDING,
    TOKENS,
    TOP_K,
    WIDTH,
    exact_bridge,
    validate_visit,
)


class InklingSituDownProjectionBridgeTests(unittest.TestCase):
    def _matching_arrays(self):
        situ = np.ones((TOKENS, TOP_K, WIDTH), dtype=np.float32)
        down = np.ones((TOKENS, TOP_K, EMBEDDING), dtype=np.float32)
        ids = np.arange(TOKENS * TOP_K, dtype=np.int32).reshape(TOKENS, TOP_K)
        return situ, down, ids

    def test_exact_bridge_accepts_identical_arrays(self):
        array = np.array([1.0, 2.0], dtype=np.float32)
        exact_bridge("test", array, array.copy())

    def test_exact_bridge_rejects_different_values(self):
        with self.assertRaisesRegex(AssertionError, "does not match bitwise"):
            exact_bridge(
                "test",
                np.array([1.0], dtype=np.float32),
                np.array([2.0], dtype=np.float32),
            )

    def test_exact_bridge_rejects_different_shapes(self):
        with self.assertRaisesRegex(AssertionError, "does not match bitwise"):
            exact_bridge(
                "test",
                np.ones((2, 2), dtype=np.float32),
                np.ones((4,), dtype=np.float32),
            )

    def test_validate_visit_accepts_matching_bridge(self):
        situ, down, ids = self._matching_arrays()
        result = validate_visit(situ, situ, ids, ids, down, down, down)
        self.assertTrue(result["situ_to_iq4_nl_input_bitwise"])
        self.assertTrue(result["topk_expert_ids_bitwise"])
        self.assertEqual(result["tokens"], TOKENS)

    def test_validate_visit_rejects_nonfinite_values(self):
        situ, down, ids = self._matching_arrays()
        situ[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            validate_visit(situ, situ, ids, ids, down, down, down)

    def test_validate_visit_rejects_mismatched_ids(self):
        situ, down, ids = self._matching_arrays()
        other = ids + 1
        with self.assertRaisesRegex(AssertionError, "expert IDs"):
            validate_visit(situ, situ, ids, other, down, down, down)


if __name__ == "__main__":
    unittest.main()
