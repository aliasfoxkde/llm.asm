#!/usr/bin/env python3
import hashlib
import unittest


from gguf_q6_k import decode_q6_k
from verify_q6_k_reader_actual_inventory import verify_payload


class ActualQ6KReaderInventoryTests(unittest.TestCase):
    def test_generic_reader_payload_matches_expected_hashes(self):
        payload = bytes(210)
        decoded_hash = hashlib.sha256(decode_q6_k(payload, (256,)).tobytes()).hexdigest()
        tensor = {
            "name": "blk.0.attn_k.weight",
            "shape": [256],
            "type_id": 14,
            "type_name": "Q6_K",
            "offset": 0,
            "byte_size": 210,
        }
        expected = {
            "name": tensor["name"],
            "shape": [256],
            "offset": 0,
            "payload_bytes": 210,
            "payload_sha256": hashlib.sha256(payload).hexdigest(),
            "decoded_f32_sha256": decoded_hash,
        }
        result = verify_payload(tensor, payload, expected)
        self.assertTrue(result["matches_compiled_oracle_evidence"])

    def test_payload_hash_mismatch_rejected(self):
        payload = bytes(210)
        tensor = {
            "name": "blk.0.attn_k.weight",
            "shape": [256],
            "type_id": 14,
            "type_name": "Q6_K",
            "offset": 0,
            "byte_size": 210,
        }
        expected = {
            "name": tensor["name"],
            "shape": [256],
            "offset": 0,
            "payload_bytes": 210,
            "payload_sha256": "bad",
            "decoded_f32_sha256": "unused",
        }
        with self.assertRaisesRegex(ValueError, "payload hash mismatch"):
            verify_payload(tensor, payload, expected)


if __name__ == "__main__":
    unittest.main()
