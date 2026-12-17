#!/usr/bin/env python3
"""Verify the committed P1.440 worker-scaling captures and summaries."""

import json
import statistics
from pathlib import Path

import pytest
from bench_helpers import sha256

ROOT = Path("docs/history/evidence/2026-12-09-p1-440-scaling")
EXPECTED_WORKERS = (1, 2, 3, 4, 6, 12)
EXPECTED_PAIRS = 7


def main() -> int:
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    raw_dir = ROOT / "raw"
    raw_files = list(raw_dir.glob("*.json"))
    if manifest["task"] != "P1.440" or manifest["execution"]["cuda_visible_devices"] != "empty":
        raise SystemExit("manifest identity or CPU-only assertion failed")
    if len(raw_files) != 70 or manifest["raw_sample_files"] != len(raw_files):
        raise SystemExit("expected exactly 70 preserved interleaved samples")
    if sha256(ROOT / "runner.bin") != manifest["artifacts"]["runner_sha256"]:
        raise SystemExit("preserved runner binary hash differs from manifest")

    base_samples = []
    for workers in EXPECTED_WORKERS[1:]:
        paired = []
        for pair in range(1, EXPECTED_PAIRS + 1):
            prefix = f"pair-{pair:02d}-candidate-{workers:02d}"
            base = json.loads((raw_dir / f"{prefix}-workers-1.json").read_text())
            candidate = json.loads((raw_dir / f"{prefix}-workers-{workers}.json").read_text())
            for sample, expected_workers in ((base, 1), (candidate, workers)):
                if sample["worker_threads"] != expected_workers:
                    raise SystemExit("sample worker count disagrees with its filename")
                if max(sample["parity_max_abs"].values()) > 1e-3:
                    raise SystemExit("sample failed the output parity threshold")
                if sample["selected_isa"] != {
                    "iq2_xxs": "ssse3",
                    "iq4_nl": "ssse3",
                }:
                    raise SystemExit("sample did not select the intended SSSE3 kernels")
            base_samples.append(base)
            base_ns = base["stages_ns"]["total_ns"]
            candidate_ns = candidate["stages_ns"]["total_ns"]
            paired.append(base_ns / candidate_ns)

        summary = manifest["paired_comparisons"][str(workers)]
        median = statistics.median(paired)
        mad = statistics.median(abs(value - median) for value in paired)
        if summary["pairs"] != EXPECTED_PAIRS:
            raise SystemExit("paired comparison count mismatch")
        if summary["selected_isa"] != {"iq2_xxs": "ssse3", "iq4_nl": "ssse3"}:
            raise SystemExit("profile summary selected unexpected kernels")
        if abs(summary["median_speedup"] - median) > 1e-12:
            raise SystemExit("paired speedup summary does not match raw samples")
        if abs(summary["speedup_mad"] - mad) > 1e-12:
            raise SystemExit("paired speedup MAD does not match raw samples")

    if len(base_samples) != 35 or manifest["execution"]["baseline_sample_count"] != 35:
        raise SystemExit("one-worker baseline sample count mismatch")
    print(
        "P1.440 evidence verified: 70 raw samples; five seven-pair comparisons; parity and hashes pass"
    )
    return 0


def test_p1_440_scaling_evidence():
    """Pytest-collectable wrapper; skips when raw T5500 captures are absent."""
    try:
        main()
    except FileNotFoundError as exc:
        pytest.skip(f"raw evidence capture absent: {exc}")


if __name__ == "__main__":
    raise SystemExit(main())
