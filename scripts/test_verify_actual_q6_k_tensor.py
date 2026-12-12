#!/usr/bin/env python3
import unittest

from verify_actual_q6_k_tensor import verify_tensor_payload


class ActualQ6KVerifierTests(unittest.TestCase):
    def test_fixture_matches_compiled_oracle(self):
        tensor = {
            "name": "blk.1.attn_k.weight",
            "shape": [256],
            "type_id": 14,
            "type_name": "Q6_K",
            "offset": 0,
            "byte_size": 210,
        }
        raw = bytes(128) + bytes([0xE4] * 64) + bytes([1] * 16) + bytes.fromhex("003c")
        result = verify_tensor_payload(tensor, raw)
        self.assertTrue(result["python_c_bitwise_equal"])
        self.assertEqual(result["blocks"], 1)

    def test_wrong_type_rejected(self):
        tensor = {
            "name": "fixture",
            "shape": [256],
            "type_id": 13,
            "type_name": "Q5_K",
            "offset": 0,
            "byte_size": 210,
        }
        with self.assertRaisesRegex(ValueError, "type ID 14"):
            verify_tensor_payload(tensor, bytes(210))

    def test_wrong_size_rejected(self):
        tensor = {
            "name": "fixture",
            "shape": [256],
            "type_id": 14,
            "type_name": "Q6_K",
            "offset": 0,
            "byte_size": 210,
        }
        with self.assertRaisesRegex(ValueError, "payload length mismatch"):
            verify_tensor_payload(tensor, bytes(209))


if __name__ == "__main__":
    unittest.main()
