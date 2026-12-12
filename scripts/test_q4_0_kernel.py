#!/usr/bin/env python3
"""Parity tests for the AVX2 Q4_0 matrix-vector kernel against the Python oracle."""

import argparse
import struct
import subprocess

import numpy as np

from q4_0_ref import dequantize_q4_0, quantize_q4_0


def run_case(binary, rows, cols, row_start, row_end, weights, x, threads=None):
    packed = b"".join(quantize_q4_0(row) for row in weights)
    payload = (
        struct.pack("<IIII", rows, cols, row_start, row_end) + packed + x.astype("<f4").tobytes()
    )
    command = [binary] + ([str(threads)] if threads is not None else [])
    result = subprocess.run(command, input=payload, capture_output=True, timeout=30)
    if result.returncode == 77:
        raise SystemExit(result.stderr.decode(errors="replace").strip())
    if result.returncode:
        raise RuntimeError(
            f"kernel harness exited {result.returncode}: {result.stderr.decode(errors='replace')}"
        )
    actual = np.frombuffer(result.stdout, dtype="<f4")
    if actual.size != rows:
        raise AssertionError(f"expected {rows} output rows, received {actual.size}")
    expected = np.zeros(rows, dtype=np.float64)
    for row in range(row_start, row_end):
        decoded = np.asarray(dequantize_q4_0(quantize_q4_0(weights[row])), dtype=np.float64)
        expected[row] = np.dot(decoded, x.astype(np.float64))
    error = np.abs(actual.astype(np.float64) - expected)
    tolerance = 4e-5 + 4e-5 * np.abs(expected)
    if not np.all(error <= tolerance):
        bad = int(np.argmax(error - tolerance))
        raise AssertionError(
            f"shape={rows}x{cols} rows={row_start}:{row_end} row={bad} "
            f"actual={actual[bad]} expected={expected[bad]} error={error[bad]} tol={tolerance[bad]}"
        )
    return float(error.max()) if error.size else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin", default="build/test_q4_0")
    parser.add_argument("--label", default="AVX2")
    parser.add_argument("--threads", type=int, choices=(1, 3))
    args = parser.parse_args()
    rng = np.random.default_rng(0x51404B)
    cases = [(1, 32), (5, 32), (8, 64), (9, 96), (17, 128), (7, 256)]
    max_error = 0.0
    for case_index, (rows, cols) in enumerate(cases):
        weights = rng.normal(0.0, 0.8, size=(rows, cols)).astype(np.float32)
        x = rng.normal(0.0, 1.1, size=cols).astype(np.float32)
        weights[0] = 0.0
        if rows > 1:
            weights[1] = 1.0
        if rows > 2:
            weights[2] = np.resize(np.array([-1.0, 1.0], np.float32), cols)
        if rows > 3:
            weights[3] = np.linspace(-2.0, 1.9, cols, dtype=np.float32)
        if case_index % 2:
            x[::2] = 0.0
        ranges = [(0, rows), (rows // 3, rows)]
        for row_start, row_end in ranges:
            max_error = max(
                max_error,
                run_case(args.bin, rows, cols, row_start, row_end, weights, x, args.threads),
            )
    thread_label = f", threads={args.threads}" if args.threads is not None else ""
    print(
        f"PASS Q4_0 {args.label} parity{thread_label}: {len(cases)} shapes, {2 * len(cases)} row ranges, max_abs_error={max_error:.8g}"
    )


if __name__ == "__main__":
    main()
