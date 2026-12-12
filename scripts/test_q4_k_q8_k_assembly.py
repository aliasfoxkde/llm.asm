#!/usr/bin/env python3
"""Synthetic assembly/C/Python checks for the baseline Q4_K row operator."""

from __future__ import annotations

import argparse
import struct
import subprocess
from pathlib import Path

import numpy as np

from ggml_q8_k import dequantize_q8_k, quantize_q8_k
from gguf_q4_k import BLOCK_BYTES, decode_q4_k

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(0xC4)
    max_c = 0.0
    max_fp64 = 0.0
    for nblocks in (1, 2, 9):
        q4 = bytearray()
        scales = ((0.03125, 0.0625), (0.125, 0.0), (0.0078125, 0.25))
        for block_index in range(nblocks):
            d, dm = scales[block_index % len(scales)]
            block = bytearray(BLOCK_BYTES)
            block[:4] = np.asarray([d, dm], dtype="<f2").tobytes()
            block[4:16] = rng.integers(0, 256, 12, dtype=np.uint8).tobytes()
            block[16:] = rng.integers(0, 256, 128, dtype=np.uint8).tobytes()
            q4.extend(block)
        activation = rng.normal(0, 0.8, nblocks * 256).astype(np.float32)
        q8 = quantize_q8_k(activation)
        payload = struct.pack("<I", nblocks) + q4 + q8
        completed = subprocess.run([str(args.bin)], input=payload, capture_output=True, check=True)
        assembly, c_oracle = np.frombuffer(completed.stdout, dtype="<f4")
        c_error = abs(float(assembly) - float(c_oracle))
        max_c = max(max_c, c_error)
        weights = decode_q4_k(bytes(q4), (nblocks * 256,)).astype(np.float64)
        x = dequantize_q8_k(q8, nblocks * 256).astype(np.float64)
        reference = float(np.dot(weights, x))
        fp64_error = abs(float(assembly) - reference)
        max_fp64 = max(max_fp64, fp64_error)
        if c_error > 1e-6 or fp64_error > 0.05 + 2e-5 * abs(reference):
            raise AssertionError(
                f"Q4_K parity failed for {nblocks} blocks: C={c_error}, FP64={fp64_error}"
            )
    invalid = subprocess.run([str(args.bin), "--invalid"], capture_output=True)
    if invalid.returncode:
        raise AssertionError("Q4_K operator did not reject invalid ABI arguments")
    print(
        f"PASS Q4_K x Q8_K scalar row: blocks=1/2/9, assembly/C max error {max_c:.7g}, Python FP64-dot max error {max_fp64:.7g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
