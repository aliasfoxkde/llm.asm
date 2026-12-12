#!/usr/bin/env python3
"""Round-trip and malformed-input tests for versioned .asmbin tensor metadata."""

import struct
import unittest

from asmbin_metadata import (
    DTYPE_F32,
    DTYPE_Q4_0,
    DTYPE_Q8,
    GLOBAL_LAYER,
    LAYOUT_F32,
    LAYOUT_Q4_0,
    LAYOUT_Q8_SPLIT_F16,
    TensorDescriptor,
    decode_table,
    encode_table,
)


class TensorMetadataTests(unittest.TestCase):
    def descriptors(self):
        return (
            TensorDescriptor(13, GLOBAL_LAYER, DTYPE_F32, LAYOUT_F32, (4,), 0, 16),
            TensorDescriptor(1, GLOBAL_LAYER, DTYPE_Q8, LAYOUT_Q8_SPLIT_F16, (2, 64), 64, 136),
            TensorDescriptor(6, 0, DTYPE_Q4_0, LAYOUT_Q4_0, (2, 64), 256, 72),
        )

    def test_round_trip_preserves_type_shape_offsets_and_lengths(self):
        descriptors = self.descriptors()
        encoded = encode_table(descriptors)
        self.assertEqual(decode_table(encoded, 1024), descriptors)

    def test_rejects_short_or_wrong_version_header(self):
        with self.assertRaises(ValueError):
            decode_table(b"ATMD", 1024)
        encoded = bytearray(encode_table(self.descriptors()))
        struct.pack_into("<H", encoded, 4, 99)
        with self.assertRaises(ValueError):
            decode_table(encoded, 1024)

    def test_rejects_truncated_or_extra_table_bytes(self):
        encoded = encode_table(self.descriptors())
        for bad in (encoded[:-1], encoded + b"\0"):
            with self.assertRaises(ValueError):
                decode_table(bad, 1024)

    def test_rejects_bad_tensor_length_and_out_of_file_range(self):
        bad_length = TensorDescriptor(
            1, GLOBAL_LAYER, DTYPE_Q8, LAYOUT_Q8_SPLIT_F16, (2, 64), 64, 135
        )
        with self.assertRaises(ValueError):
            encode_table((bad_length,))
        encoded = bytearray(encode_table(self.descriptors()))
        # First entry starts after the 16-byte metadata header; replace its offset with the file end.
        struct.pack_into("<Q", encoded, 16 + 24, 1024)
        with self.assertRaises(ValueError):
            decode_table(encoded, 1024)

    def test_rejects_duplicate_identity_and_overlapping_ranges(self):
        duplicate = TensorDescriptor(13, GLOBAL_LAYER, DTYPE_F32, LAYOUT_F32, (4,), 32, 16)
        with self.assertRaises(ValueError):
            encode_table((self.descriptors()[0], duplicate))
        encoded = bytearray(encode_table(self.descriptors()))
        # Second descriptor range overlaps the first descriptor's 0..16 range.
        struct.pack_into("<Q", encoded, 16 + 40 + 24, 8)
        with self.assertRaises(ValueError):
            decode_table(encoded, 1024)


if __name__ == "__main__":
    unittest.main(verbosity=2)
