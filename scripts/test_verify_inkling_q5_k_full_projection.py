import unittest

import numpy as np
from verify_inkling_q5_k_full_projection import python_ordered_matvec, quantize_q8_k_activation


class InklingFullProjectionTests(unittest.TestCase):
    def test_q8_k_activation_uses_256_element_blocks(self):
        source = np.zeros(512, dtype=np.float32)
        source[0] = 1.0
        source[1] = -0.5
        source[256] = -2.0
        source[257] = 1.0
        actual = quantize_q8_k_activation(source)
        self.assertEqual(actual[0], np.float32(1.0))
        self.assertEqual(actual[1], np.float32(-64.0 / 127.0))
        self.assertEqual(actual[256], np.float32(-2.0))
        self.assertEqual(actual[257], np.float32(64.0 * 2.0 / 127.0))
        self.assertEqual(np.count_nonzero(actual[2:256]), 0)
        self.assertEqual(np.count_nonzero(actual[258:]), 0)

    def test_q8_k_activation_rejects_partial_blocks(self):
        with self.assertRaisesRegex(ValueError, "complete Q8_K blocks"):
            quantize_q8_k_activation(np.zeros(255, dtype=np.float32))

    def test_python_ordered_matvec_computes_matrix_vector_product(self):
        decoded = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        activation = np.array([5.0, 6.0], dtype=np.float32)
        result = python_ordered_matvec(decoded, activation)
        self.assertEqual(len(result), 2)
        self.assertAlmostEqual(result[0], 17.0, delta=1e-5)
        self.assertAlmostEqual(result[1], 39.0, delta=1e-5)

    def test_python_ordered_matvec_rejects_dimension_mismatch(self):
        decoded = np.array([[1.0, 2.0]], dtype=np.float32)
        activation = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "dimensions differ"):
            python_ordered_matvec(decoded, activation)

    def test_python_ordered_matvec_rejects_1d_input(self):
        decoded = np.array([1.0, 2.0], dtype=np.float32)
        activation = np.array([1.0], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "dimensions differ"):
            python_ordered_matvec(decoded, activation)


if __name__ == "__main__":
    unittest.main()
