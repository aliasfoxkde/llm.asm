#!/usr/bin/env python3
"""Small deterministic checks for the raw GGUF header reader."""

from __future__ import annotations

import random
import struct
import tempfile
import unittest
from pathlib import Path

from gguf_raw_metadata_inventory import GGML_TYPES, Reader


def gguf_string(value: str) -> bytes:
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def minimal_gguf(second_type: int = 42, q2_offset: int = 32) -> bytes:
    data = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 2, 7))
    data += (
        gguf_string("general.architecture") + struct.pack("<I", 8) + gguf_string("inkling2_loop")
    )
    data += gguf_string("general.alignment") + struct.pack("<II", 4, 32)
    data += gguf_string("inkling2_loop.loop.gate_rank") + struct.pack("<II", 4, 64)
    tokens = ["<|pad|>", "<|eos|>", "ordinary", "<|end_message|>"]
    data += (
        gguf_string("tokenizer.ggml.tokens")
        + struct.pack("<I", 9)
        + struct.pack("<IQ", 8, len(tokens))
    )
    data += b"".join(gguf_string(token) for token in tokens)
    data += (
        gguf_string("tokenizer.ggml.token_type") + struct.pack("<I", 9) + struct.pack("<IQ", 5, 4)
    )
    data += struct.pack("<4i", 3, 3, 1, 3)
    data += gguf_string("tokenizer.ggml.eos_token_id") + struct.pack("<II", 4, 1)
    data += gguf_string("tokenizer.ggml.eot_token_id") + struct.pack("<II", 4, 1)
    data += gguf_string("weights.f32") + struct.pack("<IQ", 1, 4) + struct.pack("<IQ", 0, 0)
    data += (
        gguf_string("weights.q2")
        + struct.pack("<IQ", 1, 64)
        + struct.pack("<IQ", second_type, q2_offset)
    )
    data += b"\0" * ((-len(data)) % 32)
    data += b"\0" * 50
    return bytes(data)


class RawMetadataInventoryTest(unittest.TestCase):
    def test_raw_type_ids_and_quantized_size(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "tiny.gguf"
            path.write_bytes(minimal_gguf())
            with Reader(path) as reader:
                result = reader.inventory()
        self.assertEqual(result["architecture"], "inkling2_loop")
        self.assertEqual(result["metadata"]["inkling2_loop.loop.gate_rank"], 64)
        self.assertEqual(result["tensor_count"], 2)
        self.assertEqual(result["tensors"][1]["type_id"], 42)
        self.assertEqual(result["tensors"][1]["type_name"], "Q2_0")
        self.assertEqual(result["tensors"][1]["byte_size"], 18)

    def test_unknown_type_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "unknown.gguf"
            path.write_bytes(minimal_gguf(second_type=99))
            with self.assertRaisesRegex(ValueError, "unknown GGML type ID 99"):
                with Reader(path) as reader:
                    reader.inventory()

    def test_selected_special_token_metadata_is_projected_without_expanding_full_vocab(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "tiny.gguf"
            path.write_bytes(minimal_gguf())
            with Reader(path, special_token_ids=(1, 3)) as reader:
                result = reader.inventory()
        meta = result["metadata"]
        self.assertEqual(meta["tokenizer.ggml.eos_token_id"], 1)
        self.assertEqual(meta["tokenizer.ggml.eot_token_id"], 1)
        self.assertEqual(
            meta["tokenizer.ggml.tokens"],
            {"count": 4, "selected": {"1": "<|eos|>", "3": "<|end_message|>"}},
        )
        self.assertEqual(
            meta["tokenizer.ggml.token_type"], {"count": 4, "selected": {"1": 3, "3": 3}}
        )

    def test_selected_array_index_must_be_in_range(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "tiny.gguf"
            path.write_bytes(minimal_gguf())
            with self.assertRaisesRegex(ValueError, "index is out of range"):
                with Reader(path, special_token_ids=(4,)) as reader:
                    reader.inventory()

    def test_truncated_file_fails_closed(self) -> None:
        payload = minimal_gguf()
        for cut in (4, 16, len(payload) // 2, len(payload) - 1):
            with self.subTest(cut=cut), tempfile.TemporaryDirectory() as temp_dir:
                path = Path(temp_dir) / "tiny.gguf"
                path.write_bytes(payload[:cut])
                # Any truncation point must fail closed with a ValueError;
                # the exact message depends on where the cut lands.
                with self.assertRaises(ValueError):
                    with Reader(path) as reader:
                        reader.inventory()

    def test_tensor_beyond_file_and_overflow_rejected(self) -> None:
        for offset, label in ((1 << 63, "overflow"), (1 << 40, "beyond-file")):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as temp_dir:
                path = Path(temp_dir) / "tiny.gguf"
                path.write_bytes(minimal_gguf(q2_offset=offset))
                with self.assertRaisesRegex(ValueError, "tensor extends beyond file"):
                    with Reader(path) as reader:
                        reader.inventory()

    def test_unaligned_tensor_offset_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "tiny.gguf"
            path.write_bytes(minimal_gguf(q2_offset=1))
            with self.assertRaisesRegex(ValueError, "unaligned tensor offset"):
                with Reader(path) as reader:
                    reader.inventory()

    def test_overlapping_tensors_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "tiny.gguf"
            # weights.f32 occupies [data_offset, data_offset+16); placing the
            # Q2 tensor at relative offset 0 makes the payloads overlap.
            path.write_bytes(minimal_gguf(q2_offset=0))
            with self.assertRaisesRegex(ValueError, "overlapping tensors"):
                with Reader(path) as reader:
                    reader.inventory()

    def test_registry_type_ids_and_block_sizes_match_pinned_traits(self) -> None:
        expected = {
            0: (1, 4, "F32"),
            8: (32, 34, "Q8_0"),
            12: (256, 144, "Q4_K"),
            13: (256, 176, "Q5_K"),
            14: (256, 210, "Q6_K"),
            16: (256, 66, "IQ2_XXS"),
            17: (256, 74, "IQ2_XS"),
            18: (256, 98, "IQ3_XXS"),
            19: (256, 50, "IQ1_S"),
            20: (32, 18, "IQ4_NL"),
            21: (256, 110, "IQ3_S"),
            22: (256, 82, "IQ2_S"),
            23: (256, 136, "IQ4_XS"),
            30: (1, 2, "BF16"),
            42: (64, 18, "Q2_0"),
        }
        self.assertEqual(GGML_TYPES, expected)

    def test_fuzz_mutations_fail_closed_or_stay_consistent(self) -> None:
        payload = minimal_gguf()
        rng = random.Random(20261220)
        for iteration in range(150):
            mutated = bytearray(payload)
            for _ in range(rng.randint(1, 4)):
                position = rng.randrange(len(mutated))
                mutation = rng.random()
                if mutation < 0.5:
                    mutated[position] = rng.randrange(256)
                elif mutation < 0.75:
                    del mutated[position:]
                else:
                    mutated[position] ^= 1 << rng.randrange(8)
            with self.subTest(iteration=iteration), tempfile.TemporaryDirectory() as temp_dir:
                path = Path(temp_dir) / "tiny.gguf"
                path.write_bytes(bytes(mutated))
                try:
                    with Reader(path) as reader:
                        result = reader.inventory()
                except ValueError:
                    continue
                # A successful parse must stay internally consistent.
                self.assertEqual(result["tensor_count"], len(result["tensors"]))
                self.assertGreaterEqual(result["data_offset"], 0)
                for tensor in result["tensors"]:
                    self.assertGreater(tensor["byte_size"], 0)
                    self.assertGreaterEqual(tensor["offset"], result["data_offset"])
                    self.assertEqual(tensor["alignment"], 0)


if __name__ == "__main__":
    unittest.main()
