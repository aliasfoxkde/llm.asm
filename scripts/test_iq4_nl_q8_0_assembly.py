#!/usr/bin/env python3
"""Synthetic assembly/C/Python checks for IQ4_NL x upstream Q8_0 dot blocks."""

from __future__ import annotations

import struct
import subprocess
from pathlib import Path

import numpy as np
from ggml_q8_0 import dequantize_q8_0, quantize_q8_0
from gguf_iq4_nl import BLOCK_BYTES, decode_iq4_nl

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, default=ROOT / "build/test_iq4_nl_runtime")
    args = parser.parse_args()
    rng = np.random.default_rng(0x1A40)
    max_c = max_fp64 = 0.0
    for q8_blocks in (1, 36, 288):
        nblocks = q8_blocks
        weights = bytearray()
        for i in range(nblocks):
            block = bytearray(BLOCK_BYTES)
            block[:2] = np.asarray([0.03125 * (1 + i % 4)], dtype="<f2").tobytes()
            block[2:] = rng.integers(0, 256, 16, dtype=np.uint8).tobytes()
            weights.extend(block)
        x = rng.normal(0, 0.7, q8_blocks * 32).astype(np.float32)
        q8 = quantize_q8_0(x)
        row_bytes = nblocks * BLOCK_BYTES
        proto = struct.pack("<IQQQQ", nblocks, 1, 0, 1, row_bytes) + weights + q8
        result = subprocess.run(
            [str(args.bin)], input=proto, capture_output=True, check=True
        )
        assembly, oracle = np.frombuffer(result.stdout, dtype="<f4")
        c_error = abs(float(assembly) - float(oracle))
        max_c = max(max_c, c_error)
        w = decode_iq4_nl(bytes(weights), (nblocks * 32,)).astype(np.float64)
        activation = dequantize_q8_0(q8, q8_blocks * 32).astype(np.float64)
        fp64_error = abs(float(assembly) - float(np.dot(w, activation)))
        max_fp64 = max(max_fp64, fp64_error)
        if c_error > 1e-6 or fp64_error > 0.005 + 2e-5 * abs(float(assembly)):
            raise AssertionError(
                f"IQ4_NL/Q8_0 parity failed for {q8_blocks} blocks: C={c_error}, FP64={fp64_error}"
            )
        edge_q8 = bytearray(q8)
        edge_q8[2 + (q8_blocks // 2) % 32] = 0x80
        edge_proto = (
            struct.pack("<IQQQQ", nblocks, 1, 0, 1, row_bytes) + weights + edge_q8
        )
        edge_result = subprocess.run(
            [str(args.bin)], input=edge_proto, capture_output=True, check=True
        )
        edge_assembly, edge_oracle = np.frombuffer(edge_result.stdout, dtype="<f4")
        if not np.array_equal(
            edge_assembly.view(np.uint32), edge_oracle.view(np.uint32)
        ):
            raise AssertionError(
                f"IQ4_NL/Q8_0 -128 fallback mismatch for {q8_blocks} blocks"
            )
    print(
        f"PASS IQ4_NL x Q8_0 row: blocks=1/36/288, scalar/SSSE3/auto bitwise parity, -128 fallback, assembly/C max error {max_c:.7g}, Python FP64-dot max error {max_fp64:.7g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
