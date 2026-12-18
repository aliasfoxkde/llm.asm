import unittest

import numpy as np
from verify_inkling_ffn_moe_weighted_capture import EMBEDDING, TOP_K, validate_product


class InklingFfnMoeWeightedCaptureTests(unittest.TestCase):
    def test_validate_product_accepts_correct_weighting(self):
        expert_outputs = np.random.rand(8, TOP_K, EMBEDDING).astype(np.float32)
        normalized_weights = np.random.rand(8, TOP_K).astype(np.float32)
        applied_weights = (normalized_weights * np.float32(8.0)).astype(np.float32)
        expected = (expert_outputs * applied_weights[:, :, None]).astype(np.float32)
        result = validate_product(expert_outputs, normalized_weights, applied_weights, expected)
        self.assertEqual(result["weighted_values"], 8 * TOP_K * EMBEDDING)
        self.assertTrue(result["applied_weights_bitwise_match_scale"])

    def test_validate_product_rejects_wrong_applied_weights(self):
        expert_outputs = np.random.rand(8, TOP_K, EMBEDDING).astype(np.float32)
        normalized_weights = np.random.rand(8, TOP_K).astype(np.float32)
        applied_weights = np.random.rand(8, TOP_K).astype(np.float32)
        expected = (expert_outputs * applied_weights[:, :, None]).astype(np.float32)
        with self.assertRaisesRegex(AssertionError, "differ from normalized weights"):
            validate_product(expert_outputs, normalized_weights, applied_weights, expected)

    def test_validate_product_rejects_wrong_output(self):
        expert_outputs = np.random.rand(8, TOP_K, EMBEDDING).astype(np.float32)
        normalized_weights = np.random.rand(8, TOP_K).astype(np.float32)
        applied_weights = (normalized_weights * np.float32(8.0)).astype(np.float32)
        wrong_output = np.random.rand(8, TOP_K, EMBEDDING).astype(np.float32)
        with self.assertRaisesRegex(AssertionError, "weighted expert output differs"):
            validate_product(expert_outputs, normalized_weights, applied_weights, wrong_output)


if __name__ == "__main__":
    unittest.main()
