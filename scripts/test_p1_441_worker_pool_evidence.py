#!/usr/bin/env python3
"""Verify both preserved P1.441 spawn/persistent-pool matrices."""

import json
import statistics
from pathlib import Path

import pytest
from bench_helpers import sha256

ROOT = Path("docs/history/evidence/2026-12-09-p1-441-worker-pool")
WORKERS = (1, 2, 3, 4, 6, 12)
MODES = ("spawn", "pool")
PAIRS = 7
EXPECTED_BUNDLE = "0ef5767117f15df940989353a1af3304f9e07df84c182d87cf258777c44da114"


def read_sample(
    raw_dir: Path, pair: int, workers: int, mode: str, candidate: int | None = None
) -> dict:
    candidate = candidate or (workers if workers != 1 else 2)
    path = raw_dir / (f"pair-{pair:02d}-candidate-{candidate:02d}-{mode}-workers-{workers}.json")
    return json.loads(path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def check_sample(sample: dict, mode: str, workers: int) -> None:
    if sample["worker_mode"] != mode or sample["worker_threads"] != workers:
        raise SystemExit("raw sample mode/worker identity mismatch")
    if sample["selected_isa"] != {"iq2_xxs": "ssse3", "iq4_nl": "ssse3"}:
        raise SystemExit("raw sample selected an unexpected ISA")
    if max(sample["parity_max_abs"].values()) > 1e-3:
        raise SystemExit("raw sample parity exceeds the accepted tolerance")


def verify_run(manifest_path: Path, raw_dir: Path) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_files = list(raw_dir.glob("*.json"))
    expected_files = PAIRS * (len(WORKERS) - 1) * len(MODES) * 2
    if manifest["task"] != "P1.441":
        raise SystemExit("manifest task identity mismatch")
    if manifest["execution"]["cuda_visible_devices"] != "empty":
        raise SystemExit("manifest must prove CUDA was hidden for CPU measurements")
    if len(raw_files) != expected_files or manifest["raw_sample_files"] != expected_files:
        raise SystemExit(f"expected {expected_files} paired raw samples")
    if sha256(ROOT / "runner.bin") != manifest["artifacts"]["runner_sha256"]:
        raise SystemExit("preserved runner hash differs from manifest")
    provenance = manifest["source_provenance"]
    if sha256(ROOT / "runner-source-p1-441.c") != provenance["native_source_sha256"]:
        raise SystemExit("native source hash differs from measured provenance")
    if (
        sha256(Path("scripts/benchmark_inkling_layer4_moe_scaling.py"))
        != provenance["matrix_driver_sha256"]
    ):
        raise SystemExit("matrix driver hash differs from measured provenance")
    if manifest["artifacts"]["bundle_sha256"] != EXPECTED_BUNDLE:
        raise SystemExit("input bundle differs from the pinned P1.437 capture")

    for mode in MODES:
        if manifest["execution"]["worker_modes"].count(mode) != 1:
            raise SystemExit("worker mode missing from execution manifest")
        for workers in WORKERS:
            values = []
            for pair in range(1, PAIRS + 1):
                if workers == 1:
                    for candidate in WORKERS[1:]:
                        # The filename is candidate-specific; check every baseline
                        # because each candidate has an independent interleaved pair.
                        baseline_path = raw_dir / (
                            f"pair-{pair:02d}-candidate-{candidate:02d}-{mode}-workers-1.json"
                        )
                        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
                        check_sample(baseline, mode, 1)
                        values.append(baseline)
                    continue

                baseline = read_sample(raw_dir, pair, 1, mode)
                measured = read_sample(raw_dir, pair, workers, mode)
                check_sample(baseline, mode, 1)
                check_sample(measured, mode, workers)
                values.append(measured)

            profile = manifest["profiles"][mode][str(workers)]
            expected_samples = PAIRS * (len(WORKERS) - 1) if workers == 1 else PAIRS
            if profile["pairs"] != expected_samples:
                raise SystemExit("profile repeat count mismatch")
            expected_median = statistics.median(
                sample["stages_ns"]["total_ns"] for sample in values
            )
            if abs(profile["stages"]["total_ns"]["median_ns"] - expected_median) > 1e-6:
                raise SystemExit("profile median does not match raw samples")
            if workers == 1:
                if manifest["execution"]["baseline_sample_count"][mode] != expected_samples:
                    raise SystemExit("one-worker baseline sample count mismatch")
                continue

            ratios = []
            for pair in range(1, PAIRS + 1):
                base = read_sample(raw_dir, pair, 1, mode, candidate=workers)
                measured = read_sample(raw_dir, pair, workers, mode)
                ratios.append(base["stages_ns"]["total_ns"] / measured["stages_ns"]["total_ns"])
            summary = manifest["paired_comparisons"][mode][str(workers)]
            middle = statistics.median(ratios)
            mad = statistics.median(abs(value - middle) for value in ratios)
            if summary["pairs"] != PAIRS or abs(summary["median_speedup"] - middle) > 1e-12:
                raise SystemExit("paired speedup summary does not match raw captures")
            if abs(summary["speedup_mad"] - mad) > 1e-12:
                raise SystemExit("paired speedup spread does not match raw captures")

            direct_ratios = []
            direct_process_ratios = []
            for pair in range(1, PAIRS + 1):
                spawn = read_sample(raw_dir, pair, workers, "spawn")
                pool = read_sample(raw_dir, pair, workers, "pool")
                direct_ratios.append(spawn["stages_ns"]["total_ns"] / pool["stages_ns"]["total_ns"])
                direct_process_ratios.append(
                    spawn["process_wall_ns_including_startup"]
                    / pool["process_wall_ns_including_startup"]
                )
            direct = manifest["pool_over_spawn_comparisons"][str(workers)]
            direct_middle = statistics.median(direct_ratios)
            direct_mad = statistics.median(abs(value - direct_middle) for value in direct_ratios)
            if direct["pairs"] != PAIRS:
                raise SystemExit("pool/spawn paired comparison count mismatch")
            if abs(direct["median_speedup"] - direct_middle) > 1e-12:
                raise SystemExit("pool/spawn summary does not match raw captures")
            if abs(direct["speedup_mad"] - direct_mad) > 1e-12:
                raise SystemExit("pool/spawn spread does not match raw captures")
            if (
                abs(
                    direct["median_process_wall_speedup"] - statistics.median(direct_process_ratios)
                )
                > 1e-12
            ):
                raise SystemExit("pool/spawn process-wall summary does not match raw captures")


def main() -> int:
    manifests = [
        (ROOT / "manifest.json", ROOT / "raw"),
        (ROOT / "repeat-2-manifest.json", ROOT / "repeat-2-raw"),
    ]
    for manifest_path, raw_dir in manifests:
        verify_run(manifest_path, raw_dir)
    combined = json.loads((ROOT / "repeat-summary.json").read_text(encoding="utf-8"))
    for workers in WORKERS[1:]:
        stage_ratios = []  # type: ignore[var-annotated]
        process_ratios = []  # type: ignore[var-annotated]
        for manifest_path, _ in manifests:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            direct = manifest["pool_over_spawn_comparisons"][str(workers)]
            stage_ratios.extend(row["speedup"] for row in direct["pair_results"])
            process_ratios.extend(
                row["baseline_process_wall_ns"] / row["candidate_process_wall_ns"]
                for row in direct["pair_results"]
            )
        middle = statistics.median(stage_ratios)
        mad = statistics.median(abs(value - middle) for value in stage_ratios)
        process_middle = statistics.median(process_ratios)
        entry = combined["worker_counts"][str(workers)]
        if abs(entry["pool_over_spawn_slice_speedup_median"] - middle) > 1e-12:
            raise SystemExit("combined repeat summary median does not match run manifests")
        if abs(entry["pool_over_spawn_slice_speedup_mad"] - mad) > 1e-12:
            raise SystemExit("combined repeat summary spread does not match run manifests")
        if abs(entry["pool_over_spawn_process_wall_speedup_median"] - process_middle) > 1e-12:
            raise SystemExit("combined process-wall summary does not match run manifests")
    print("P1.441 evidence verified: two 140-sample matrices; spawn/pool parity and summaries pass")
    return 0


def test_p1_441_worker_pool_evidence():
    """Pytest-collectable wrapper; skips when raw T5500 captures are absent."""
    try:
        main()
    except FileNotFoundError as exc:
        pytest.skip(f"raw evidence capture absent: {exc}")


if __name__ == "__main__":
    raise SystemExit(main())
