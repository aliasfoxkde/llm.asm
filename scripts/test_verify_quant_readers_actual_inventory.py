#!/usr/bin/env python3
import hashlib
import unittest

from gguf_iq4_nl import decode_iq4_nl
from gguf_q2_to_asmbin import GGML_IQ4_NL, GGML_Q4_K, GGML_Q5_K
from gguf_q4_k import decode_q4_k
from gguf_q5_k import decode_q5_k
from verify_quant_readers_actual_inventory import verify_payload


class ActualQuantReaderTests(unittest.TestCase):
    def test_synthetic_blocks_pass_through_reader(self):
        fixtures = [
            ("IQ4_NL", GGML_IQ4_NL, 32, 18, decode_iq4_nl),
            ("Q4_K", GGML_Q4_K, 256, 144, decode_q4_k),
            ("Q5_K", GGML_Q5_K, 256, 176, decode_q5_k),
        ]
        for type_name, type_id, elements, nbytes, decoder in fixtures:
            with self.subTest(type_name=type_name):
                payload = bytes(nbytes)
                decoded = decoder(payload, (elements,))
                tensor = {
                    "name": f"fixture.{type_name}",
                    "shape": [elements],
                    "type_name": type_name,
                    "type_id": type_id,
                    "offset": 0,
                    "byte_size": nbytes,
                }
                expected = {
                    "name": tensor["name"],
                    "shape": [elements],
                    "offset": 0,
                    "payload_bytes": nbytes,
                    "payload_sha256": hashlib.sha256(payload).hexdigest(),
                    "decoded_f32_sha256": hashlib.sha256(decoded.tobytes()).hexdigest(),
                }
                result = verify_payload(tensor, payload, expected)
                self.assertTrue(result["matches_compiled_oracle_evidence"])

    def test_bad_payload_hash_rejected(self):
        payload = bytes(144)
        tensor = {
            "name": "fixture",
            "shape": [256],
            "type_name": "Q4_K",
            "type_id": 12,
            "offset": 0,
            "byte_size": 144,
        }
        expected = {
            "name": "fixture",
            "shape": [256],
            "offset": 0,
            "payload_bytes": 144,
            "payload_sha256": "wrong",
            "decoded_f32_sha256": "unused",
        }
        with self.assertRaisesRegex(ValueError, "payload hash mismatch"):
            verify_payload(tensor, payload, expected)

    def test_rejects_unsupported_type_name(self):
        payload = bytes(144)
        tensor = {
            "name": "fixture",
            "shape": [256],
            "type_name": "Q8_0",
            "type_id": 12,
            "offset": 0,
            "byte_size": 144,
        }
        expected = {"name": "fixture", "shape": [256], "offset": 0, "payload_bytes": 144}
        with self.assertRaisesRegex(ValueError, "unsupported or inconsistent tensor type"):
            verify_payload(tensor, payload, expected)

    def test_rejects_metadata_mismatch(self):
        payload = bytes(144)
        tensor = {
            "name": "fixture",
            "shape": [256],
            "type_name": "Q4_K",
            "type_id": 12,
            "offset": 0,
            "byte_size": 144,
        }
        expected = {"name": "fixture", "shape": [512], "offset": 0, "payload_bytes": 144}
        with self.assertRaisesRegex(ValueError, "metadata disagrees"):
            verify_payload(tensor, payload, expected)

    def test_rejects_payload_length_mismatch(self):
        payload = bytes(100)
        tensor = {
            "name": "fixture",
            "shape": [256],
            "type_name": "Q4_K",
            "type_id": 12,
            "offset": 0,
            "byte_size": 144,
        }
        expected = {"name": "fixture", "shape": [256], "offset": 0, "payload_bytes": 144}
        with self.assertRaisesRegex(ValueError, "payload length mismatch"):
            verify_payload(tensor, payload, expected)


if __name__ == "__main__":
    unittest.main()
