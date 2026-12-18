import tempfile
import unittest
from pathlib import Path

from verify_inkling_q5_k_model_projection import EXPECTED_EMBEDDING_WIDTH, parse_capture


def capture_text(width=EXPECTED_EMBEDDING_WIDTH, layer=48):
    activation = ",".join(["0x0p+0"] * width)
    return (
        "format\tinkling-output-projection-input-v1\n"
        "prompt\tWhat is 1 + 1?\n"
        "prompt_token_count\t8\n"
        "last_prompt_token_id\t30\n"
        f"logical_layer_count\t{layer}\n"
        f"capture_layer_id\t{layer}\n"
        f"embedding_width\t{width}\n"
        "output_logit_token_id\t0\n"
        "output_logit_hex\t0x1.0p+0\n"
        f"activation_hex\t{activation}\n"
    )


class InklingModelProjectionCaptureTests(unittest.TestCase):
    def test_pinned_final_activation_capture_parses(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.tsv"
            path.write_text(capture_text())
            activation, logit, metadata = parse_capture(path)
        self.assertEqual(activation.size, EXPECTED_EMBEDDING_WIDTH)
        self.assertEqual(float(logit), 1.0)
        self.assertEqual(metadata["capture_layer_id"], "48")

    def test_wrong_layer_and_width_reject(self):
        for content in (capture_text(layer=47), capture_text(width=EXPECTED_EMBEDDING_WIDTH - 1)):
            with self.subTest(content_length=len(content)), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "capture.tsv"
                path.write_text(content)
                with self.assertRaisesRegex(ValueError, "unexpected"):
                    parse_capture(path)

    def test_duplicate_and_nonfinite_activation_reject(self):
        text = capture_text().replace(
            "prompt_token_count\t8\n", "prompt_token_count\t8\nprompt_token_count\t8\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.tsv"
            path.write_text(text)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                parse_capture(path)
            path.write_text(
                capture_text().replace("activation_hex\t0x0p+0", "activation_hex\tnan", 1)
            )
            with self.assertRaisesRegex(ValueError, "finite"):
                parse_capture(path)

    def test_wrong_prompt_rejects(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.tsv"
            path.write_text(capture_text().replace("What is 1 + 1?", "Wrong prompt"))
            with self.assertRaisesRegex(ValueError, "prompt differs"):
                parse_capture(path)

    def test_wrong_format_rejects(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.tsv"
            path.write_text(capture_text().replace("inkling-output-projection-input-v1", "wrong"))
            with self.assertRaisesRegex(ValueError, "format are invalid"):
                parse_capture(path)

    def test_incomplete_activation_width_rejects(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.tsv"
            path.write_text(
                capture_text().replace(
                    "activation_hex\t" + "0x0p+0," * 100, "activation_hex\t0x0p+0"
                )
            )
            with self.assertRaisesRegex(ValueError, "width is incomplete"):
                parse_capture(path)


if __name__ == "__main__":
    unittest.main()
