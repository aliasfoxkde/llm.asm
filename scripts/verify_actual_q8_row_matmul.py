#!/usr/bin/env python3
"""Run one repacked real Q8_0 row through the production assembly matmul."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from repack_gguf_q8_0 import repack_q8_0_split_rows


ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "scripts/reference/q8_matmul_row_harness.c"


def verify(tensor_name: str, source_payload: bytes, output_path: Path | None = None) -> dict:
    rows, columns = 2304, 1024
    row_source_bytes = (columns // 32) * 34
    if len(source_payload) != rows * row_source_bytes:
        raise ValueError("source payload is not the pinned tensor's exact Q8_0 length")
    source_row = source_payload[:row_source_bytes]
    project_row = repack_q8_0_split_rows(source_row, 1, columns)
    rng = np.arange(columns, dtype=np.float32)
    activation = np.cos(rng * np.float32(0.017)).astype(np.float32)

    with tempfile.TemporaryDirectory(prefix="real-q8-matmul-") as temp:
        obj = Path(temp) / "matmul.o"
        binary = Path(temp) / "q8_row"
        subprocess.run(
            [
                "nasm",
                "-f",
                "elf64",
                "-DFAST_Q8=1",
                "-Ishared/",
                "shared/matmul.asm",
                "-o",
                str(obj),
            ],
            cwd=ROOT,
            check=True,
        )
        subprocess.run(
            ["gcc", "-O2", "-no-pie", str(HARNESS), str(obj), "-o", str(binary)], check=True
        )
        proc = subprocess.run(
            [str(binary)],
            input=project_row + activation.astype("<f4").tobytes(),
            stdout=subprocess.PIPE,
            check=True,
        )
    if len(proc.stdout) != 4:
        raise ValueError("assembly harness returned invalid output length")
    actual = np.frombuffer(proc.stdout, dtype="<f4")[0]

    codes = (
        np.frombuffer(project_row[:columns], dtype=np.int8)
        .astype(np.float32)
        .reshape(columns // 32, 32)
    )
    scales = np.frombuffer(project_row[columns:], dtype="<f2").astype(np.float32)
    xb = activation.reshape(columns // 32, 32)
    maxima = np.max(np.abs(xb), axis=1)
    x_scales = (maxima * np.float32(1.0 / 127.0)).astype(np.float32)
    inverses = np.where(maxima > 0, np.float32(127.0) / maxima, np.float32(0.0)).astype(np.float32)
    xq = np.clip(np.rint(xb * inverses[:, None]), -127, 127).astype(np.int8)
    dots = np.sum(codes.astype(np.int32) * xq.astype(np.int32), axis=1).astype(np.float32)
    reference = np.sum(dots * (scales * x_scales), dtype=np.float32)
    error = float(abs(float(actual) - float(reference)))
    if error >= 1e-5:
        raise ValueError(f"assembly result error {error} exceeds 1e-5")

    result = {
        "tensor": tensor_name,
        "row_index": 0,
        "columns": columns,
        "source_row_sha256": hashlib.sha256(source_row).hexdigest(),
        "project_row_sha256": hashlib.sha256(project_row).hexdigest(),
        "activation_sha256": hashlib.sha256(activation.astype("<f4").tobytes()).hexdigest(),
        "assembly_output": float(actual),
        "reference_output": float(reference),
        "max_abs_error": error,
        "tolerance": 1e-5,
        "cpu_assembly_matmul_passed": True,
    }
    if output_path:
        output_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tensor_name")
    parser.add_argument("payload", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.tensor_name, args.payload.read_bytes(), args.out)
    print(
        f"PASS: {result['tensor']} row0 through assembly matmul, error={result['max_abs_error']:.3e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
