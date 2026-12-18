import tempfile
import unittest
from pathlib import Path

from verify_inkling_ffn_router_probs_capture import parse


class InklingFfnRouterProbsCaptureTests(unittest.TestCase):
    def test_parse_accepts_valid_trace(self):
        content = (
            "format\tinkling-ffn-router-probs-capture-v1\n"
            "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
            "prompt_token_count\t8\n"
            "state_slots\t11,29,41\n"
            "visit\t11\n"
            "role\trouter_logits\n"
            "op\tMUL_MAT\n"
            "type\tf32\n"
            "shape\t128,8,1,1\n"
            "values_hex\t0x1p+0,0x1p+0\n"
            "visit_end\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            path.write_text(content)
            metadata, visits = parse(path, "inkling-ffn-router-probs-capture-v1")
        self.assertEqual(metadata["prompt_token_count"], "8")
        self.assertIn("11", visits)

    def test_parse_rejects_wrong_format(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            path.write_text("format\twrong-format\n")
            with self.assertRaisesRegex(ValueError, "trace format mismatch"):
                parse(path, "inkling-ffn-router-probs-capture-v1")

    def test_parse_rejects_duplicate_visit(self):
        content = "format\tinkling-ffn-router-probs-capture-v1\nvisit\t11\nvisit\t11\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            path.write_text(content)
            with self.assertRaisesRegex(ValueError, "duplicate visit"):
                parse(path, "inkling-ffn-router-probs-capture-v1")


if __name__ == "__main__":
    unittest.main()
