#!/usr/bin/env python3
"""Test baseline-safe Q6_K x Q8_K scalar projection against C and Python."""

from __future__ import annotations

import argparse
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ggml_q8_k import dequantize_q8_k, quantize_q8_k  # noqa: E402
from gguf_q6_k import BLOCK_BYTES as Q6_BYTES  # noqa: E402
from gguf_q6_k import decode_q6_k  # noqa: E402


def run(binary: Path, q6: bytes, q8: bytes, nblocks: int) -> tuple[float, float]:
    payload = struct.pack("<I", nblocks) + q6 + q8
    completed = subprocess.run([str(binary)], input=payload, capture_output=True, timeout=10)
    if completed.returncode:
        raise RuntimeError(
            f"Q6_K harness exited {completed.returncode}: "
            f"{completed.stderr.decode(errors='replace')}"
        )
    values = np.frombuffer(completed.stdout, dtype="<f4")
    if values.size != 2:
        raise AssertionError("invalid Q6_K harness result vector")
    return float(values[0]), float(values[1])


def make_blocks(nblocks: int, seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    blocks = bytearray(rng.integers(0, 256, nblocks * Q6_BYTES, dtype=np.uint8).tobytes())
    for block, scale in enumerate((0.75, 1.5, 0.25, 2.0, 0.5, 1.25, 0.375, 0.875, 1.75)):
        if block == nblocks:
            break
        offset = block * Q6_BYTES
        blocks[offset + 208 : offset + 210] = np.asarray([scale], dtype="<f2").tobytes()
    return bytes(blocks)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, default=ROOT / "build/test_q6_k_q8_k")
    args = parser.parse_args()
    rng = np.random.default_rng(0x51364B)
    max_c_error = max_python_error = 0.0
    for nblocks in (1, 2, 9):
        q6 = make_blocks(nblocks, 0x6000 + nblocks)
        activation = rng.normal(0.0, 0.8, nblocks * 256).astype(np.float32)
        q8 = quantize_q8_k(activation)
        assembly, c_reference = run(args.bin, q6, q8, nblocks)
        c_error = abs(assembly - c_reference)
        if c_error != 0.0:
            raise AssertionError(f"assembly/C mismatch for {nblocks} blocks: {c_error}")
        weights = decode_q6_k(q6, (nblocks * 256,))
        quantized_activation = dequantize_q8_k(q8, nblocks * 256)
        python_reference = float(
            np.sum(weights.astype(np.float64) * quantized_activation.astype(np.float64))
        )
        py_error = abs(assembly - python_reference)
        if py_error > 0.05 + 2e-5 * abs(python_reference):
            raise AssertionError(f"assembly/Python mismatch for {nblocks} blocks: {py_error}")
        max_c_error = max(max_c_error, c_error)
        max_python_error = max(max_python_error, py_error)

    invalid = subprocess.run([str(args.bin), "--invalid"], capture_output=True, timeout=5)
    if invalid.returncode:
        raise AssertionError("invalid Q6_K operator arguments were not rejected")
    print(
        f"PASS Q6_K x Q8_K scalar row: blocks=1/2/9, assembly/C max error "
        f"{max_c_error:.7g}, Python FP64-dot max error {max_python_error:.7g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
