import unittest

import numpy as np
from verify_inkling_ffn_gate_up_input_capture import require_bitwise_match


class InklingFfnGateUpInputCaptureTests(unittest.TestCase):
    def test_require_bitwise_match_accepts_identical_arrays(self):
        expected = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        actual = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        require_bitwise_match("test", expected, actual, "11")

    def test_require_bitwise_match_rejects_different_values(self):
        expected = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        actual = np.array([1.0, 2.0, 4.0], dtype=np.float32)
        with self.assertRaisesRegex(AssertionError, "differs at slot 11"):
            require_bitwise_match("test", expected, actual, "11")

    def test_require_bitwise_match_rejects_different_shapes(self):
        expected = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        actual = np.array([1.0, 2.0], dtype=np.float32)
        with self.assertRaisesRegex(AssertionError, "differs at slot 29"):
            require_bitwise_match("test", expected, actual, "29")

    def test_require_bitwise_match_handles_empty_arrays(self):
        expected = np.array([], dtype=np.float32)
        actual = np.array([], dtype=np.float32)
        require_bitwise_match("test", expected, actual, "41")


if __name__ == "__main__":
    unittest.main()
