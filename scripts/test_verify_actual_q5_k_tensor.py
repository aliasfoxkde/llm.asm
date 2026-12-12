#!/usr/bin/env python3
import unittest

from verify_actual_q5_k_tensor import verify_tensor_payload


class ActualQ5KVerifierTests(unittest.TestCase):
    def test_synthetic_payload_matches_compiled_oracle(self):
        tensor = {
            "name": "blk.0.attn_k.weight",
            "shape": [256],
            "type_id": 13,
            "type_name": "Q5_K",
            "offset": 0,
            "byte_size": 176,
        }
        raw = bytes.fromhex("003c 0000") + bytes(12) + bytes([0xFF] * 32) + bytes([0x21] * 128)
        result = verify_tensor_payload(tensor, raw)
        self.assertTrue(result["python_c_bitwise_equal"])
        self.assertEqual(result["blocks"], 1)

    def test_wrong_type_rejected(self):
        tensor = {
            "name": "fixture",
            "shape": [256],
            "type_id": 12,
            "type_name": "Q4_K",
            "offset": 0,
            "byte_size": 176,
        }
        with self.assertRaisesRegex(ValueError, "type ID 13"):
            verify_tensor_payload(tensor, bytes(176))

    def test_wrong_size_rejected(self):
        tensor = {
            "name": "fixture",
            "shape": [256],
            "type_id": 13,
            "type_name": "Q5_K",
            "offset": 0,
            "byte_size": 176,
        }
        with self.assertRaisesRegex(ValueError, "payload length mismatch"):
            verify_tensor_payload(tensor, bytes(175))


if __name__ == "__main__":
    unittest.main()
