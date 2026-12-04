#!/usr/bin/env python3
"""Small deterministic checks for the raw GGUF header reader."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

from gguf_raw_metadata_inventory import Reader


def gguf_string(value: str) -> bytes:
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def minimal_gguf(second_type: int = 42) -> bytes:
    data = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 2, 3))
    data += gguf_string("general.architecture") + struct.pack("<I", 8) + gguf_string("inkling2_loop")
    data += gguf_string("general.alignment") + struct.pack("<II", 4, 32)
    data += gguf_string("inkling2_loop.loop.gate_rank") + struct.pack("<II", 4, 64)
    data += gguf_string("weights.f32") + struct.pack("<IQ", 1, 4) + struct.pack("<IQ", 0, 0)
    data += gguf_string("weights.q2") + struct.pack("<IQ", 1, 64) + struct.pack("<IQ", second_type, 32)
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


if __name__ == "__main__":
    unittest.main()
