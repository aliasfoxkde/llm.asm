import gzip
import tempfile
import unittest
from pathlib import Path

from verify_inkling_ffn_residual import parse


def _write_trace(path: Path, lines: list[str]) -> None:
    with gzip.open(path, "wt") as stream:
        stream.write("\n".join(lines) + "\n")


def _visit_lines(index: int, slot: int, values_hex: str) -> list[str]:
    lines = [f"visit\t{index}", f"slot\t{slot}"]
    for role, node in (
        ("prior_l_out", f"l_out-{slot - 1}"),
        ("attn_out", f"attn_out-{slot}"),
        ("ffn_inp", f"ffn_inp-{slot}"),
    ):
        lines.append(f"role\t{role}")
        lines.append(f"node\t{node}")
        lines.append("shape\t2304,8,1,1")
        lines.append("type\tf32")
        lines.append(f"values_hex\t{values_hex}")
    return lines


class InklingFfnResidualParseTests(unittest.TestCase):
    def test_parse_accepts_valid_trace(self):
        values_hex = ",".join(["0x1p+0"] * (2304 * 8))
        lines = ["format\tinkling-ffn-residual-capture-v1", "source_revision\tabc"]
        for index, slot in enumerate((11, 29, 41)):
            lines.extend(_visit_lines(index, slot, values_hex))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv.gz"
            _write_trace(path, lines)
            metadata, visits = parse(path)
        self.assertEqual(metadata["source_revision"], "abc")
        self.assertEqual(len(visits), 3)
        self.assertEqual(set(visits[0]["roles"]), {"prior_l_out", "attn_out", "ffn_inp"})
        self.assertEqual(visits[0]["roles"]["ffn_inp"]["values"].size, 2304 * 8)

    def test_parse_rejects_wrong_format(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv.gz"
            _write_trace(path, ["format\twrong"])
            with self.assertRaisesRegex(ValueError, "trace format mismatch"):
                parse(path)

    def test_parse_rejects_value_count_mismatch(self):
        lines = [
            "format\tinkling-ffn-residual-capture-v1",
            "visit\t0",
            "role\tprior_l_out",
            "shape\t2304,8,1,1",
            "values_hex\t0x1p+0,0x1p+0",
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv.gz"
            _write_trace(path, lines)
            with self.assertRaisesRegex(ValueError, "value count mismatch"):
                parse(path)

    def test_parse_rejects_field_before_role(self):
        lines = [
            "format\tinkling-ffn-residual-capture-v1",
            "visit\t0",
            "node\tl_out-10",
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv.gz"
            _write_trace(path, lines)
            with self.assertRaisesRegex(ValueError, "field node before role"):
                parse(path)


if __name__ == "__main__":
    unittest.main()
