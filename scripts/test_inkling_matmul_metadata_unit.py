import unittest
from types import SimpleNamespace

from test_inkling_matmul_metadata import parse_trace, summarize_records


def record(
    name="output.weight",
    op_id=28,
    type_id=13,
    weight_ne="2304,201024,1,1",
    input_ne="2304,8,1,1",
    output_ne="201024,8,1,1",
):
    return {
        "weight_name": name,
        "op_id": str(op_id),
        "weight_type": str(type_id),
        "input_type": "0",
        "output_type": "0",
        "weight_ne": weight_ne,
        "input_ne": input_ne,
        "output_ne": output_ne,
    }


class MatmulMetadataTests(unittest.TestCase):
    def test_maps_source_and_generated_uses(self):
        catalog = [
            SimpleNamespace(
                name="output.weight",
                ggml_type_id=13,
                ggml_type_name="Q5_K",
                rank=2,
                shape=(2304, 201024),
            )
        ]
        result = summarize_records(
            [record(), record("node_1", type_id=0, weight_ne="2304,1,1,1", output_ne="2304,8,1,1")],
            catalog,
        )
        self.assertEqual(result["source_tensor_matrix_uses"], 1)
        self.assertEqual(result["generated_fp32_intermediate_uses"], 1)
        self.assertEqual(result["standalone_operator_type_ids"], [13])

    def test_rejects_source_type_mismatch(self):
        catalog = [
            SimpleNamespace(
                name="output.weight",
                ggml_type_id=13,
                ggml_type_name="Q5_K",
                rank=2,
                shape=(2304, 201024),
            )
        ]
        with self.assertRaisesRegex(ValueError, "type/shape mismatch"):
            summarize_records([record(type_id=14)], catalog)

    def test_rejects_unmapped_non_temporary_weight(self):
        with self.assertRaisesRegex(ValueError, "unmapped non-temporary"):
            summarize_records([record("blk.999.attn.weight")], [])

    def test_rejects_invalid_graph_operation(self):
        with self.assertRaisesRegex(ValueError, "unexpected GGML matrix op"):
            summarize_records([record(op_id=7)], [])

    def test_trace_parser_rejects_out_of_order_record(self):
        import tempfile
        from pathlib import Path

        text = (
            "format\tinkling-matmul-metadata-v1\n"
            "prompt\tWhat is 1 + 1?\n"
            "prompt_token_count\t8\n"
            "last_prompt_token_id\t30\n"
            "record_count\t1\n"
            "record_start\t1\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            path.write_text(text)
            with self.assertRaisesRegex(ValueError, "out-of-order"):
                parse_trace(path)


if __name__ == "__main__":
    unittest.main()
