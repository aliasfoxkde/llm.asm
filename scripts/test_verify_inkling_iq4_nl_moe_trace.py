import tempfile
import unittest
from pathlib import Path

from verify_inkling_iq4_nl_moe_trace import parse_trace


class IndexedIQ4NLTraceTests(unittest.TestCase):
    def test_valid_record(self):
        text = """format\tinkling-iq4-nl-projection-traces-v1
prompt\tWhat is 1 + 1?
prompt_token_count\t1
last_prompt_token_id\t30
capture_count\t1
record_start\t0
weight_name\tblk.2.ffn_down_exps.weight
weight_ggml_type_id\t20
input_width\t32
output_width\t1
expert_count\t128
selection_count\t1
source_token_slots\t1
captured_token_slot\t0
expert_ids\t127
activation_hex\t0x1p+0
projection_hex\t0x1p+0
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            path.write_text(text)
            header, records = parse_trace(path)
        self.assertEqual(header["capture_count"], "1")
        self.assertEqual(records[0]["expert_ids"], "127")

    def test_rejects_out_of_order_records(self):
        text = """format\tinkling-iq4-nl-projection-traces-v1
prompt\tWhat is 1 + 1?
prompt_token_count\t1
last_prompt_token_id\t30
capture_count\t1
record_start\t1
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            path.write_text(text)
            with self.assertRaises(ValueError):
                parse_trace(path)


if __name__ == "__main__":
    unittest.main()
