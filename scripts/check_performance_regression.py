"""Performance regression testing utilities.

This module provides tools for detecting performance regressions
in benchmark results.
"""

import json
import sys
from pathlib import Path
from typing import Any


def load_benchmark_results(results_path: Path) -> dict[str, Any]:
    """Load benchmark results from JSON file.

    Args:
        results_path: Path to benchmark results JSON file

    Returns:
        Dictionary of benchmark results
    """
    with open(results_path) as f:
        result: dict[str, Any] = json.load(f)
        return result


def check_performance_regression(
    results_path: Path,
    threshold_percent: float = 10.0,
) -> bool:
    """Check for performance regressions in benchmark results.

    Args:
        results_path: Path to benchmark results JSON file
        threshold_percent: Percentage threshold for regression detection

    Returns:
        True if regressions detected, False otherwise
    """
    try:
        results = load_benchmark_results(results_path)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Error loading benchmark results: {e}")
        return False

    regressions = []

    # Check each benchmark
    for benchmark_name, benchmark_data in results.get("benchmarks", {}).items():
        current_mean = benchmark_data.get("mean", 0)
        baseline_mean = benchmark_data.get("baseline_mean", current_mean)

        if baseline_mean > 0:
            change_percent = ((current_mean - baseline_mean) / baseline_mean) * 100

            if change_percent > threshold_percent:
                regressions.append(
                    {
                        "benchmark": benchmark_name,
                        "current": current_mean,
                        "baseline": baseline_mean,
                        "change_percent": change_percent,
                    }
                )

    if regressions:
        print(f"⚠️  Performance regressions detected ({len(regressions)}):")
        for reg in regressions:
            print(
                f"  - {reg['benchmark']}: "
                f"{reg['baseline']:.2f} → {reg['current']:.2f} "
                f"({reg['change_percent']:+.1f}%)"
            )
        return True
    else:
        print("✅ No performance regressions detected")
        return False


def generate_performance_report(results_path: Path, output_path: Path | None = None) -> str:
    """Generate a performance report from benchmark results.

    Args:
        results_path: Path to benchmark results JSON file
        output_path: Optional path to write report

    Returns:
        Performance report as string
    """
    results = load_benchmark_results(results_path)

    report_lines = ["# Performance Report", ""]

    # Summary
    total_benchmarks = len(results.get("benchmarks", {}))
    report_lines.append(f"Total benchmarks: {total_benchmarks}")
    report_lines.append("")

    # Detailed results
    report_lines.append("## Benchmark Results")
    report_lines.append("")

    for benchmark_name, benchmark_data in results.get("benchmarks", {}).items():
        report_lines.append(f"### {benchmark_name}")
        report_lines.append(f"- Mean: {benchmark_data.get('mean', 0):.2f}")
        report_lines.append(f"- Stddev: {benchmark_data.get('stddev', 0):.2f}")
        report_lines.append(f"- Ops: {benchmark_data.get('ops', 0):.2f}")
        report_lines.append(f"- Rounds: {benchmark_data.get('rounds', 0)}")
        report_lines.append("")

    report = "\n".join(report_lines)

    if output_path:
        with open(output_path, "w") as f:
            f.write(report)

    return report


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python check_performance_regression.py <results.json> [threshold%]")
        sys.exit(1)

    results_path = Path(sys.argv[1])
    threshold = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0

    has_regressions = check_performance_regression(results_path, threshold)
    sys.exit(1 if has_regressions else 0)
