from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_inkling_conv_trace import TRACE_FIELDS, parse_trace, validate_binding


class InklingConvTraceVerifierTests(unittest.TestCase):
    def valid_record(self) -> dict[str, str]:
        values = {
            "format": "inkling-static-conv-trace-v1",
            "prompt": "What is 1 + 1?",
            "prompt_token_count": "8",
            "weight_name": "blk.0.ffn_post_conv.weight",
            "weight_type": "0",
            "weight_ne": "4,2304",
            "physical_layer": "0",
            "pass_index": "0",
            "state_slot": "0",
            "channel_offset": "4352",
            "channels": "2304",
            "history_len": "3",
            "token_count": "8",
            "history_hex": "0x0p+0",
            "current_hex": "0x0p+0",
            "kernel_hex": "0x0p+0",
            "convolution_hex": "0x0p+0",
        }
        self.assertEqual(set(values), TRACE_FIELDS)
        return values

    def test_rejects_wrong_visit_state_slot(self) -> None:
        record = self.valid_record()
        record["state_slot"] = "1"
        with self.assertRaisesRegex(ValueError, "visit/state-slot"):
            validate_binding(record)

    def test_rejects_drifted_tensor_shape(self) -> None:
        record = self.valid_record()
        record["weight_ne"] = "3,2304"
        with self.assertRaisesRegex(ValueError, "descriptor"):
            validate_binding(record)

    def test_rejects_wrong_planner_offset(self) -> None:
        record = self.valid_record()
        record["channel_offset"] = "2048"
        with self.assertRaisesRegex(ValueError, "channel offset"):
            validate_binding(record)

    def test_rejects_duplicate_or_missing_trace_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            path.write_text("format\tinkling-static-conv-trace-v1\nformat\tduplicate\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                parse_trace(path)
            path.write_text("format\tinkling-static-conv-trace-v1\n")
            with self.assertRaisesRegex(ValueError, "fields"):
                parse_trace(path)


if __name__ == "__main__":
    unittest.main()
