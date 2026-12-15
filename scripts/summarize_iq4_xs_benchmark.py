#!/usr/bin/env python3
"""Summarize interleaved scalar/SSE IQ4_XS projection timings."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = {"scalar": [], "sse41": []}  # type: ignore[var-annotated]
    for _line_number, line in enumerate(args.raw.read_text(encoding="utf-8").splitlines(), 1):
        if line.startswith("rep\t") or not line:
            continue
        rep, order, variant, duration, output_rows, checksum = line.split("\t")
        rows[variant].append(
            {
                "rep": int(rep),
                "order": int(order),
                "duration_ns": int(duration),
                "output_rows": int(output_rows),
                "checksum": float(checksum),
            }
        )
    if any(len(samples) != 11 for samples in rows.values()):
        raise ValueError("expected exactly eleven samples for each kernel")
    scalar_times = [sample["duration_ns"] for sample in rows["scalar"]]
    sse_times = [sample["duration_ns"] for sample in rows["sse41"]]
    scalar_median = statistics.median(scalar_times)
    sse_median = statistics.median(sse_times)
    result = {
        "metric": "warm-cache projection-only latency for 8 fixed layer-4 Q inputs",
        "rows": 3072,
        "width": 2304,
        "tokens_per_sample": 8,
        "macs_per_sample": 3072 * 2304 * 8,
        "warmup_runs_per_kernel": 1,
        "measurement_repetitions_per_kernel": 11,
        "order": "alternating scalar-first and SSE4.1-first",
        "scalar": {
            "samples_ns": scalar_times,
            "median_ns": scalar_median,
            "mad_ns": statistics.median(abs(value - scalar_median) for value in scalar_times),
            "min_ns": min(scalar_times),
            "max_ns": max(scalar_times),
            "mac_per_second_at_median": 3072 * 2304 * 8 / (scalar_median / 1e9),
        },
        "sse41": {
            "samples_ns": sse_times,
            "median_ns": sse_median,
            "mad_ns": statistics.median(abs(value - sse_median) for value in sse_times),
            "min_ns": min(sse_times),
            "max_ns": max(sse_times),
            "mac_per_second_at_median": 3072 * 2304 * 8 / (sse_median / 1e9),
        },
        "sse41_speedup_over_scalar": scalar_median / sse_median,
        "raw_rows": [sample for variant in ("scalar", "sse41") for sample in rows[variant]],
        "full_model_performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"scalar median {scalar_median:.0f} ns; SSE4.1 median {sse_median:.0f} ns; "
        f"speedup {result['sse41_speedup_over_scalar']:.3f}x"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
