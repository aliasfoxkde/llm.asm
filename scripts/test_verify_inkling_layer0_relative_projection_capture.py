import tempfile
import unittest
from pathlib import Path

from verify_inkling_layer0_relative_projection_capture import parse


class InklingLayer0RelativeProjectionCaptureTests(unittest.TestCase):
    def test_parse_accepts_valid_capture(self):
        content = (
            "format\tinkling-layer0-relative-projection-v1\n"
            "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
            "prompt\tWhat is 1 + 1?\n"
            "prompt_token_count\t8\n"
            "rcur_callback\tRcur-0\n"
            "role\trelative_projection_input\n"
            "type\tF32\n"
            "shape\t2304,8,1,1\n"
            "node_name\tblk.0.attn_rel.weight\n"
            "values_hex\t0x1p+0\n"
            "visit_end\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.tsv"
            path.write_text(content)
            header, records = parse(path)
        self.assertEqual(header["prompt"], "What is 1 + 1?")
        self.assertIn("relative_projection_input", records)

    def test_parse_rejects_wrong_format(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.tsv"
            path.write_text("format\twrong-format\n")
            with self.assertRaisesRegex(
                ValueError, "unsupported relative projection capture format"
            ):
                parse(path)

    def test_parse_rejects_duplicate_role(self):
        content = (
            "format\tinkling-layer0-relative-projection-v1\n"
            "role\trelative_projection_input\n"
            "type\tF32\n"
            "role\trelative_projection_input\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.tsv"
            path.write_text(content)
            with self.assertRaisesRegex(ValueError, "duplicate capture role"):
                parse(path)


if __name__ == "__main__":
    unittest.main()
