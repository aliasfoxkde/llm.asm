import tempfile
import unittest
from pathlib import Path

from test_inkling_all_q5_projections import expected_occurrences, parse_trace


class AllQ5TraceParserTests(unittest.TestCase):
    def write(self, text):
        tmp = tempfile.TemporaryDirectory()
        path = Path(tmp.name) / "trace.tsv"
        path.write_text(text)
        self.addCleanup(tmp.cleanup)
        return path

    def test_preserves_order_and_repeated_occurrences(self):
        trace = (
            "format\tinkling-q5-projection-traces-v1\n"
            "prompt\tWhat is 1 + 1?\n"
            "prompt_token_count\t8\n"
            "last_prompt_token_id\t30\n"
            "capture_count\t2\n"
            "record_start\t0\n"
            "weight_name\tblk.8.attn_k.weight\n"
            "weight_ggml_type_id\t13\n"
            "input_width\t2304\n"
            "output_width\t1024\n"
            "captured_token_count\t8\n"
            "activation_hex\t0x1p+0\n"
            "projection_hex\t0x1p+1\n"
            "record_start\t1\n"
            "weight_name\tblk.8.attn_k.weight\n"
            "weight_ggml_type_id\t13\n"
            "input_width\t2304\n"
            "output_width\t1024\n"
            "captured_token_count\t8\n"
            "activation_hex\t0x1p+2\n"
            "projection_hex\t0x1p+3\n"
        )
        header, records = parse_trace(self.write(trace))
        self.assertEqual(header["capture_count"], "2")
        self.assertEqual([r["weight_name"] for r in records],
                         ["blk.8.attn_k.weight", "blk.8.attn_k.weight"])
        self.assertEqual(expected_occurrences("blk.8.attn_k.weight"), 3)
        self.assertEqual(expected_occurrences("blk.5.attn_v.weight"), 1)
        self.assertEqual(expected_occurrences("output.weight"), 1)

    def test_rejects_out_of_order_records(self):
        trace = (
            "format\tinkling-q5-projection-traces-v1\n"
            "prompt\tWhat is 1 + 1?\n"
            "prompt_token_count\t8\n"
            "last_prompt_token_id\t30\n"
            "capture_count\t1\n"
            "record_start\t1\n"
        )
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            parse_trace(self.write(trace))

    def test_rejects_duplicate_fields(self):
        trace = (
            "format\tinkling-q5-projection-traces-v1\n"
            "prompt\tWhat is 1 + 1?\n"
            "prompt\tduplicate\n"
        )
        with self.assertRaisesRegex(ValueError, "duplicate"):
            parse_trace(self.write(trace))

    def test_rejects_incomplete_record(self):
        trace = (
            "format\tinkling-q5-projection-traces-v1\n"
            "prompt\tWhat is 1 + 1?\n"
            "prompt_token_count\t8\n"
            "last_prompt_token_id\t30\n"
            "capture_count\t1\n"
            "record_start\t0\n"
            "weight_name\tblk.8.attn_k.weight\n"
        )
        with self.assertRaisesRegex(ValueError, "unterminated"):
            parse_trace(self.write(trace))


if __name__ == "__main__":
    unittest.main()
