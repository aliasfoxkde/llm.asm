#!/usr/bin/env python3
"""Deterministic tests for the pinned FFN recurrent-state byte mapping."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from verify_inkling_ffn_conv_state_address import derive_visit, validate


class FfnConvStateAddressTest(unittest.TestCase):
    def test_derives_pinned_slot_addresses(self) -> None:
        result = derive_visit(11)
        self.assertEqual(result["history_view_byte_offset_in_row"], 52224)
        self.assertEqual(result["history_view_bytes"], 27648)
        self.assertEqual(result["state_write_byte_offset_in_sequence"], 930816)
        self.assertEqual(derive_visit(29)["state_write_byte_offset_in_sequence"], 2368512)
        self.assertEqual(derive_visit(41)["state_write_byte_offset_in_sequence"], 3326976)

    def test_rejects_invalid_slot(self) -> None:
        for slot in (-1, 48):
            with self.subTest(slot=slot), self.assertRaises(ValueError):
                derive_visit(slot)
        with self.assertRaises(TypeError):
            derive_visit(True)

    def test_validates_cross_pass_source_evidence(self) -> None:
        evidence = {
            "model_sha256": "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb",
            "one_state_allocation_across_passes": True,
            "visits": [
                {
                    "physical_layer": 11,
                    "pass_index": index,
                    "state_slot": slot,
                    "roles": {
                        "ffn_post": {"offset": 4352, "end": 6656, "outside_slice_unchanged": True}
                    },
                }
                for index, slot in enumerate((11, 29, 41))
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            path.write_text(json.dumps(evidence))
            result = validate(path)
        self.assertEqual([item["state_slot"] for item in result["visits"]], [11, 29, 41])
        evidence["visits"][1]["state_slot"] = 11  # type: ignore[index]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            path.write_text(json.dumps(evidence))
            with self.assertRaisesRegex(ValueError, "topology"):
                validate(path)


if __name__ == "__main__":
    unittest.main()
