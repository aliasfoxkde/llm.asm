from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_inkling_dynamic_conv_trace import (
    FIELDS,
    floats,
    parse_trace,
    source_equation,
    validate_binding,
)


class InklingDynamicConvTraceTests(unittest.TestCase):
    def record(self, variant: str = "K") -> dict[str, str]:
        offset = "0" if variant == "K" else "1024"
        values = {
            "format": "inkling-dynamic-conv-trace-v1",
            "prompt": "What is 1 + 1?",
            "prompt_token_count": "8",
            "static_name": f"blk.5.attn_{variant.lower()}_conv.weight",
            "static_type": "0",
            "static_ne": "4,1024",
            "dynamic_name": f"blk.5.attn_{variant.lower()}_conv_proj.weight",
            "dynamic_type": "30",
            "dynamic_ne": "2304,32",
            "physical_layer": "5",
            "pass_index": "0",
            "state_slot": "5",
            "channel_offset": offset,
            "heads": "8",
            "channels": "1024",
            "history_len": "3",
            "token_count": "8",
            "dynamic_weight_bytes_hex": "00",
            "history_hex": "0",
            "current_hex": "0",
            "kernel_hex": "0",
            "convolution_hex": "0",
            "dynamic_input_hex": "0",
            "dynamic_hex": "0",
        }
        self.assertEqual(set(values), FIELDS)
        return values

    def test_rejects_wrong_visit_slot(self) -> None:
        record = self.record()
        record["state_slot"] = "6"
        with self.assertRaisesRegex(ValueError, "visit/state-slot"):
            validate_binding(record)

    def test_v_binding_uses_disjoint_offset_1024(self) -> None:
        binding = validate_binding(self.record("V"), variant="V")
        self.assertEqual(binding[1].name, "blk.5.attn_v_conv.weight")
        self.assertEqual(binding[2].name, "blk.5.attn_v_conv_proj.weight")
        self.assertEqual(int(self.record("V")["channel_offset"]), 1024)

    def test_rejects_dynamic_tensor_shape_drift(self) -> None:
        record = self.record()
        record["dynamic_ne"] = "32,2304"
        with self.assertRaisesRegex(ValueError, "types/shapes"):
            validate_binding(record)

    def test_rejects_duplicate_and_incomplete_trace(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.tsv"
            path.write_text("format\tinkling-dynamic-conv-trace-v1\nformat\tduplicate\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                parse_trace(path)
            path.write_text("format\tinkling-dynamic-conv-trace-v1\n")
            with self.assertRaisesRegex(ValueError, "fields"):
                parse_trace(path)

    def test_source_equation_uses_token_head_tap_order_and_advancing_history(self) -> None:
        result = source_equation(
            current=[2.0, 20.0, 3.0, 30.0],
            history=[1.0, 10.0],
            upstream_conv=[0.0] * 4,
            taps=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
            channels=2,
            history_len=1,
            heads=2,
            tokens=2,
        )
        divisor = math.sqrt(5.0)
        expected = [2.4 / divisor, 30.0 / divisor, 5.7 / divisor, 67.0 / divisor]
        for actual, value in zip(result, expected, strict=False):
            self.assertAlmostEqual(actual, value, delta=1e-6)

    def test_floats_parses_hex_values(self) -> None:
        record = {"values": "0x1p0,0x2p1,0x0p+0"}
        result = floats(record, "values")
        self.assertEqual(len(result), 3)
        self.assertAlmostEqual(result[0], 1.0)
        self.assertAlmostEqual(result[1], 4.0)
        self.assertAlmostEqual(result[2], 0.0)

    def test_floats_rejects_invalid_hex(self) -> None:
        record = {"values": "not_hex"}
        with self.assertRaisesRegex(ValueError, "invalid hexadecimal"):
            floats(record, "values")

    def test_parse_trace_rejects_wrong_format(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            path.write_text(
                "format\twrong-format\n"
                + "\n".join(f"{k}\tv" for k, v in self.record().items() if k != "format")
            )
            with self.assertRaisesRegex(ValueError, "format differ"):
                parse_trace(path)

    def test_parse_trace_rejects_missing_field(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            record = self.record()
            del record["prompt"]
            path.write_text("\n".join(f"{k}\t{v}" for k, v in record.items()))
            with self.assertRaisesRegex(ValueError, "fields"):
                parse_trace(path)

    def test_parse_trace_handles_gzip(self) -> None:
        import gzip

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv.gz"
            record = self.record()
            content = "\n".join(f"{k}\t{v}" for k, v in record.items())
            with gzip.open(path, "wt") as f:
                f.write(content)
            result = parse_trace(path)
            self.assertEqual(result["format"], "inkling-dynamic-conv-trace-v1")


if __name__ == "__main__":
    unittest.main()
