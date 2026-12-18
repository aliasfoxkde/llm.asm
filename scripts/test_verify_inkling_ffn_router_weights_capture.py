import unittest

import numpy as np
from verify_inkling_ffn_router_weights_capture import EXPERTS, TOP_K, validate_gather


class InklingFfnRouterWeightsCaptureTests(unittest.TestCase):
    def test_validate_gather_accepts_correct_indexing(self):
        probabilities = np.random.rand(8, EXPERTS).astype(np.float32)
        selected = np.array([[0, 1, 2, 3, 4, 5, 6, 7]] * 8, dtype=np.int32)
        actual = np.take_along_axis(probabilities, selected, axis=1)
        result = validate_gather(probabilities, selected, actual)
        self.assertEqual(result["tokens"], 8)
        self.assertEqual(result["experts"], EXPERTS)
        self.assertTrue(result["bitwise_equal_to_indexed_probabilities"])

    def test_validate_gather_rejects_nonfinite(self):
        probabilities = np.ones((8, EXPERTS), dtype=np.float32)
        selected = np.zeros((8, TOP_K), dtype=np.int32)
        actual = np.zeros((8, TOP_K), dtype=np.float32)
        probabilities[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            validate_gather(probabilities, selected, actual)

    def test_validate_gather_rejects_out_of_range_index(self):
        probabilities = np.ones((8, EXPERTS), dtype=np.float32)
        selected = np.full((8, TOP_K), EXPERTS, dtype=np.int32)  # Out of range
        actual = np.zeros((8, TOP_K), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "out of range"):
            validate_gather(probabilities, selected, actual)

    def test_validate_gather_rejects_wrong_values(self):
        probabilities = np.ones((8, EXPERTS), dtype=np.float32)
        selected = np.zeros((8, TOP_K), dtype=np.int32)
        actual = np.ones((8, TOP_K), dtype=np.float32) * 2.0  # Wrong
        with self.assertRaisesRegex(AssertionError, "differ from indexed probabilities"):
            validate_gather(probabilities, selected, actual)


if __name__ == "__main__":
    unittest.main()
