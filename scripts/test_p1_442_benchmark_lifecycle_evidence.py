#!/usr/bin/env python3
"""Verify preserved sanitizer evidence for the layer-4 benchmark lifecycle."""

from pathlib import Path

import pytest
from bench_helpers import sha256

ROOT = Path("docs/history/evidence/2026-12-09-p1-442-benchmark-lifecycle")
EXPECTED_WORKERS = (2, 3, 6, 12)
EXPECTED_REPEATS = 9


def main() -> None:
    output = (ROOT / "asan-ubsan-validation.txt").read_text(encoding="utf-8")
    lines = output.splitlines()
    if "ERROR: AddressSanitizer" in output or "runtime error:" in output:
        raise SystemExit("sanitizer diagnostic found in validation output")
    if "LeakSanitizer" in output or "SUMMARY: AddressSanitizer" in output:
        raise SystemExit("leak or address sanitizer diagnostic found")
    if "worker_mode=pool" not in output:
        raise SystemExit("persistent pool mode missing from sanitizer run")
    if "selected_isa iq2_xxs=ssse3 iq4_nl=ssse3" not in output:
        raise SystemExit("sanitizer run did not select the expected CPU kernels")
    for worker_count in EXPECTED_WORKERS:
        marker = f"workers={worker_count}"
        try:
            start = lines.index(marker)
        except ValueError as error:
            raise SystemExit(f"missing sanitizer run for {worker_count} workers") from error
        end = next(
            (
                index
                for index in range(start + 1, len(lines))
                if lines[index].startswith("workers=")
            ),
            len(lines),
        )
        run = lines[start:end]
        sample_lines = [line for line in run if line[:1].isdigit() and "," in line]
        if len(sample_lines) != EXPECTED_REPEATS:
            raise SystemExit(f"worker count {worker_count} has an unexpected sample count")
        parity = next((line for line in run if line.startswith("parity_max_abs ")), None)
        if parity is None or "situ=1.43051147e-06" not in parity:
            raise SystemExit(f"worker count {worker_count} parity record mismatch")
    source_hash_lines = (
        (ROOT / "source-and-binary-sha256.txt").read_text(encoding="utf-8").splitlines()
    )
    current_hash = next(
        line.split()[0]
        for line in source_hash_lines
        if line.endswith("scripts/reference/inkling_layer4_moe_project_bench.c")
    )
    if sha256(Path("scripts/reference/inkling_layer4_moe_project_bench.c")) != current_hash:
        raise SystemExit("current runner source differs from sanitizer source hash")
    limitation = (ROOT / "tsan-limitation.txt").read_text(encoding="utf-8")
    if (
        "unexpected memory mapping" not in limitation
        or "no ThreadSanitizer race verdict" not in limitation
    ):
        raise SystemExit("ThreadSanitizer limitation is not clearly recorded")
    print(
        "P1.442 evidence verified: four pool sizes, 36 samples, sanitizer-clean exits, source identity"
    )


def test_p1_442_benchmark_lifecycle_evidence():
    """Pytest-collectable wrapper; skips when raw T5500 captures are absent."""
    try:
        main()
    except FileNotFoundError as exc:
        pytest.skip(f"raw evidence capture absent: {exc}")


if __name__ == "__main__":
    main()
