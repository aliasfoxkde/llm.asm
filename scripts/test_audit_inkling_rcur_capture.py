import tempfile
import unittest
from pathlib import Path

from audit_inkling_rcur_capture import parse_matmul_metadata


class InklingRcurCaptureTests(unittest.TestCase):
    def test_parse_matmul_metadata_accepts_valid_trace(self):
        content = (
            "format\tinkling-matmul-metadata-v1\n"
            "record_start\t0\n"
            "weight_name\tblk.11.attn_rel.weight\n"
            "weight_type\t30\n"
            "input_type\t0\n"
            "output_type\t0\n"
            "weight_ne\t2304,384,1,1\n"
            "input_ne\t2304,8,1,1\n"
            "output_ne\t384,8,1,1\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            path.write_text(content)
            records = parse_matmul_metadata(path)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["weight_name"], "blk.11.attn_rel.weight")

    def test_parse_matmul_metadata_rejects_wrong_format(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            path.write_text("format\twrong-format\n")
            with self.assertRaisesRegex(ValueError, "unsupported matmul metadata trace"):
                parse_matmul_metadata(path)

    def test_parse_matmul_metadata_rejects_duplicate_field(self):
        content = (
            "format\tinkling-matmul-metadata-v1\n"
            "record_start\t0\n"
            "weight_name\tblk.11.attn_rel.weight\n"
            "weight_name\tblk.11.attn_rel.weight\n"
            "output_ne\t384,8,1,1\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            path.write_text(content)
            with self.assertRaisesRegex(ValueError, "duplicate matmul metadata field"):
                parse_matmul_metadata(path)


if __name__ == "__main__":
    unittest.main()
