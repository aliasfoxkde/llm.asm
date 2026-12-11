import tempfile
import unittest
from pathlib import Path

from test_inkling_all_q6_projections import parse_trace


class Q6TraceParserTests(unittest.TestCase):
    def test_valid_single_record(self):
        contents = """format\tinkling-q6-projection-traces-v1
prompt\tWhat is 1 + 1?
prompt_token_count\t1
last_prompt_token_id\t30
capture_count\t1
record_start\t0
weight_name\tblk.0.x.weight
weight_ggml_type_id\t14
input_width\t256
output_width\t1
captured_token_count\t1
activation_hex\t0x1p+0
projection_hex\t0x1p+0
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            path.write_text(contents)
            header, records = parse_trace(path)
        self.assertEqual(header["capture_count"], "1")
        self.assertEqual(records[0]["weight_ggml_type_id"], "14")

    def test_rejects_out_of_order_record(self):
        contents = """format\tinkling-q6-projection-traces-v1
prompt\tWhat is 1 + 1?
prompt_token_count\t1
last_prompt_token_id\t30
capture_count\t1
record_start\t1
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            path.write_text(contents)
            with self.assertRaises(ValueError):
                parse_trace(path)


if __name__ == "__main__":
    unittest.main()
