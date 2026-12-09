import tempfile
import unittest
from pathlib import Path

from test_inkling_q5_projection_trace import parse_trace


class ProjectionTraceParserTests(unittest.TestCase):
    def test_accepts_exact_contract(self):
        fields = {
            "format": "inkling-q5-projection-trace-v1",
            "prompt": "What is 1 + 1?",
            "prompt_token_count": "8",
            "last_prompt_token_id": "30",
            "weight_name": "blk.0.attn_gate.weight",
            "weight_ggml_type_id": "13",
            "input_width": "2304",
            "output_width": "3072",
            "captured_token_count": "8",
            "activation_hex": "0x1p+0",
            "projection_hex": "0x1p+1",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            path.write_text("".join(f"{key}\t{value}\n" for key, value in fields.items()))
            self.assertEqual(parse_trace(path), fields)

    def test_rejects_duplicate_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            path.write_text("format\tinkling-q5-projection-trace-v1\nformat\tduplicate\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                parse_trace(path)

    def test_rejects_malformed_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            path.write_text("not a field\n")
            with self.assertRaisesRegex(ValueError, "malformed"):
                parse_trace(path)


if __name__ == "__main__":
    unittest.main()
