#!/usr/bin/env python3
import unittest

from verify_q6_k_reader_actual_tensor import TENSOR_NAME, verify


class ActualQ6KReaderTests(unittest.TestCase):
    def test_rejects_inventory_oracle_metadata_mismatch_before_fetch(self):
        inventory = {
            "file_size": 100,
            "tensors": [
                {
                    "name": "blk.1.attn_k.weight",
                    "shape": [256],
                    "type_id": 14,
                    "offset": 0,
                    "byte_size": 210,
                }
            ],
        }
        evidence = {
            "verification": {
                "shape": [256],
                "offset": 1,
                "payload_bytes": 210,
                "payload_sha256": "x",
                "decoded_f32_sha256": "y",
            }
        }
        with self.assertRaisesRegex(ValueError, "range disagrees"):
            verify(inventory, evidence, opener=lambda *args, **kwargs: self.fail("must not fetch"))

    def test_rejects_wrong_tensor_type_id(self):
        inventory = {
            "file_size": 100,
            "tensors": [
                {
                    "name": TENSOR_NAME,
                    "shape": [256],
                    "type_id": 15,
                    "offset": 0,
                    "byte_size": 210,
                }
            ],
        }
        evidence = {
            "verification": {
                "shape": [256],
                "offset": 0,
                "payload_bytes": 210,
                "payload_sha256": "x",
                "decoded_f32_sha256": "y",
            }
        }
        with self.assertRaisesRegex(ValueError, "metadata disagrees"):
            verify(inventory, evidence, opener=lambda *args, **kwargs: self.fail("must not fetch"))

    def test_rejects_multiple_matching_tensors(self):
        inventory = {
            "file_size": 100,
            "tensors": [
                {"name": TENSOR_NAME, "shape": [256], "type_id": 14, "offset": 0, "byte_size": 210},
                {
                    "name": TENSOR_NAME,
                    "shape": [256],
                    "type_id": 14,
                    "offset": 210,
                    "byte_size": 210,
                },
            ],
        }
        evidence = {"verification": {"shape": [256], "offset": 0, "payload_bytes": 210}}
        with self.assertRaisesRegex(ValueError, "expected exactly one"):
            verify(inventory, evidence, opener=lambda *args, **kwargs: self.fail("must not fetch"))


if __name__ == "__main__":
    unittest.main()
