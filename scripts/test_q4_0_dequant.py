#!/usr/bin/env python3
"""Compare the baseline-safe Q4_0 row decoder with the independent oracle."""

import argparse
import struct
import subprocess

import numpy as np

from q4_0_ref import dequantize_q4_0, quantize_q4_0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin", default="build/test_q4_0_dequant")
    args = parser.parse_args()
    rng = np.random.default_rng(0xD3A4)
    cases = [32, 64, 96, 256, 2048]
    max_error = 0.0
    for cols in cases:
        values = rng.normal(0.0, 1.25, size=cols).astype(np.float32)
        packed = quantize_q4_0(values)
        payload = struct.pack("<I", cols) + packed
        result = subprocess.run([args.bin], input=payload, capture_output=True, timeout=10)
        if result.returncode:
            raise RuntimeError(
                f"decoder exited {result.returncode}: {result.stderr.decode(errors='replace')}"
            )
        actual = np.frombuffer(result.stdout, dtype="<f4")
        expected = np.asarray(dequantize_q4_0(packed), dtype=np.float32)
        if actual.size != cols:
            raise AssertionError(f"expected {cols} values, received {actual.size}")
        error = np.abs(actual - expected)
        if not np.all(error <= 1e-7):
            raise AssertionError(f"cols={cols} max_abs={error.max()}")
        max_error = max(max_error, float(error.max()))
    print(f"PASS Q4_0 row dequant oracle: {len(cases)} sizes, max_abs_error={max_error:.8g}")


if __name__ == "__main__":
    main()
