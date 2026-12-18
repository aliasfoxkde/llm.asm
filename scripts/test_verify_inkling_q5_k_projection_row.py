import unittest

import numpy as np
from verify_inkling_q5_k_projection_row import activation_vector, projection_python


class InklingQ5KProjectionRowTests(unittest.TestCase):
    def test_activation_vector_generates_deterministic_values(self):
        result = activation_vector(8)
        self.assertEqual(len(result), 8)
        self.assertEqual(result.dtype, np.float32)
        # Check deterministic pattern: ((i * 37 + 11) % 257 - 128) / 128.0
        expected = [((i * 37 + 11) % 257 - 128) / 128.0 for i in range(8)]
        for actual, value in zip(result, expected, strict=False):
            self.assertAlmostEqual(float(actual), value, delta=1e-6)

    def test_activation_vector_handles_zero_width(self):
        result = activation_vector(0)
        self.assertEqual(len(result), 0)

    def test_projection_python_computes_dot_product(self):
        decoded = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        activation = np.array([4.0, 5.0, 6.0], dtype=np.float32)
        result = projection_python(decoded, activation)
        # 1*4 + 2*5 + 3*6 = 4 + 10 + 18 = 32
        self.assertAlmostEqual(float(result), 32.0, delta=1e-5)

    def test_projection_python_rejects_dimension_mismatch(self):
        decoded = np.array([1.0, 2.0], dtype=np.float32)
        activation = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "matching one-dimensional"):
            projection_python(decoded, activation)

    def test_projection_python_rejects_2d_input(self):
        decoded = np.array([[1.0, 2.0]], dtype=np.float32)
        activation = np.array([1.0, 2.0], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "matching one-dimensional"):
            projection_python(decoded, activation)

    def test_projection_python_handles_empty_vectors(self):
        decoded = np.array([], dtype=np.float32)
        activation = np.array([], dtype=np.float32)
        result = projection_python(decoded, activation)
        self.assertAlmostEqual(float(result), 0.0)


if __name__ == "__main__":
    unittest.main()
