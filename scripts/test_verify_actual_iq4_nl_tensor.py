#!/usr/bin/env python3
import unittest

from verify_actual_iq4_nl_tensor import verify_tensor_payload


class ActualIQ4NLVerifierTests(unittest.TestCase):
    def test_synthetic_payload_passes_compiled_oracle(self):
        tensor = {
            "name": "blk.2.ffn_down_exps.weight",
            "shape": [32],
            "type_id": 20,
            "type_name": "IQ4_NL",
            "offset": 0,
            "byte_size": 18,
        }
        payload = bytes.fromhex("003c") + bytes(range(16))
        result = verify_tensor_payload(tensor, payload)
        self.assertTrue(result["python_c_bitwise_equal"])
        self.assertEqual(result["blocks"], 1)

    def test_wrong_type_rejected(self):
        tensor = {
            "name": "fixture",
            "shape": [32],
            "type_id": 8,
            "type_name": "Q8_0",
            "offset": 0,
            "byte_size": 18,
        }
        with self.assertRaisesRegex(ValueError, "type ID 20"):
            verify_tensor_payload(tensor, bytes(18))

    def test_wrong_payload_length_rejected(self):
        tensor = {
            "name": "fixture",
            "shape": [32],
            "type_id": 20,
            "type_name": "IQ4_NL",
            "offset": 0,
            "byte_size": 18,
        }
        with self.assertRaisesRegex(ValueError, "payload length mismatch"):
            verify_tensor_payload(tensor, bytes(17))


if __name__ == "__main__":
    unittest.main()
