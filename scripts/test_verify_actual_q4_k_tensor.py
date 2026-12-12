#!/usr/bin/env python3
import unittest

from verify_actual_q4_k_tensor import verify_tensor_payload


class ActualQ4KVerifierTests(unittest.TestCase):
    def test_synthetic_payload_matches_compiled_oracle(self):
        tensor = {
            "name": "blk.0.attn_q.weight",
            "shape": [256],
            "type_id": 12,
            "type_name": "Q4_K",
            "offset": 0,
            "byte_size": 144,
        }
        raw = bytes.fromhex("003c 0000") + bytes(12) + bytes([0x99] * 128)
        result = verify_tensor_payload(tensor, raw)
        self.assertTrue(result["python_c_bitwise_equal"])
        self.assertEqual(result["blocks"], 1)

    def test_wrong_type_rejected(self):
        tensor = {
            "name": "fixture",
            "shape": [256],
            "type_id": 20,
            "type_name": "IQ4_NL",
            "offset": 0,
            "byte_size": 144,
        }
        with self.assertRaisesRegex(ValueError, "type ID 12"):
            verify_tensor_payload(tensor, bytes(144))

    def test_wrong_size_rejected(self):
        tensor = {
            "name": "fixture",
            "shape": [256],
            "type_id": 12,
            "type_name": "Q4_K",
            "offset": 0,
            "byte_size": 144,
        }
        with self.assertRaisesRegex(ValueError, "payload length mismatch"):
            verify_tensor_payload(tensor, bytes(143))


if __name__ == "__main__":
    unittest.main()
