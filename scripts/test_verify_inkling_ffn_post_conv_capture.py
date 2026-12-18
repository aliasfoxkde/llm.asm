import unittest

import numpy as np
from verify_inkling_ffn_post_conv_capture import (
    EMBEDDING,
    POST_CONV_VALUES,
    TOP_K,
    WEIGHT_SCALE,
    validate_post_conv_output,
    validate_product,
)


class InklingFfnPostConvCaptureTests(unittest.TestCase):
    def test_validate_post_conv_output_accepts_correct_size(self):
        values = np.ones(POST_CONV_VALUES, dtype=np.float32)
        result = validate_post_conv_output(values)
        self.assertEqual(result["ffn_post_conv_values"], POST_CONV_VALUES)
        self.assertAlmostEqual(result["ffn_post_conv_max_abs"], 1.0)

    def test_validate_post_conv_output_rejects_wrong_size(self):
        values = np.ones(100, dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "expected 18432"):
            validate_post_conv_output(values)

    def test_validate_post_conv_output_rejects_nonfinite(self):
        values = np.ones(POST_CONV_VALUES, dtype=np.float32)
        values[0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            validate_post_conv_output(values)

    def test_validate_product_accepts_correct_weighting(self):
        expert_outputs = np.ones((8, TOP_K, EMBEDDING), dtype=np.float32)
        normalized_weights = np.ones((8, TOP_K), dtype=np.float32)
        applied_weights = (normalized_weights * np.float32(WEIGHT_SCALE)).astype(np.float32)
        actual = (expert_outputs * applied_weights[:, :, None]).astype(np.float32)
        result = validate_product(expert_outputs, normalized_weights, applied_weights, actual)
        self.assertEqual(result["tokens"], 8)
        self.assertEqual(result["embedding_width"], EMBEDDING)
        self.assertTrue(result["applied_weights_bitwise_match_scale"])

    def test_validate_product_rejects_wrong_applied_weights(self):
        expert_outputs = np.ones((8, TOP_K, EMBEDDING), dtype=np.float32)
        normalized_weights = np.ones((8, TOP_K), dtype=np.float32)
        applied_weights = np.ones((8, TOP_K), dtype=np.float32)  # Wrong: should be * 8
        actual = (expert_outputs * applied_weights[:, :, None]).astype(np.float32)
        with self.assertRaisesRegex(
            AssertionError, "differ from normalized weights times pinned scale"
        ):
            validate_product(expert_outputs, normalized_weights, applied_weights, actual)

    def test_validate_product_rejects_nonfinite(self):
        expert_outputs = np.ones((8, TOP_K, EMBEDDING), dtype=np.float32)
        normalized_weights = np.ones((8, TOP_K), dtype=np.float32)
        applied_weights = (normalized_weights * np.float32(WEIGHT_SCALE)).astype(np.float32)
        actual = (expert_outputs * applied_weights[:, :, None]).astype(np.float32)
        actual[0, 0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "non-finite"):
            validate_product(expert_outputs, normalized_weights, applied_weights, actual)


if __name__ == "__main__":
    unittest.main()
