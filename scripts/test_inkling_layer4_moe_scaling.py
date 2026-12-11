#!/usr/bin/env python3
"""Deterministic checks for the fixed-layer worker-scaling harness."""

import importlib.util
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).with_name("benchmark_inkling_layer4_moe_scaling.py")
SPEC = importlib.util.spec_from_file_location("layer4_scaling", MODULE_PATH)
assert SPEC and SPEC.loader
SCALING = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCALING)


class ScalingHarnessTests(unittest.TestCase):
    def test_parse_cpu_ranges_and_lists(self):
        self.assertEqual(SCALING.parse_cpu_list("0-3,6,8-9"), [0, 1, 2, 3, 6, 8, 9])

    def test_rejects_descending_cpu_range(self):
        with self.assertRaises(ValueError):
            SCALING.parse_cpu_list("4-2")

    def test_parses_native_one_sample_and_parity(self):
        stdout = (
            "iteration,cpu,gate_up_ns,situ_ns,down_ns,weighting_ns,aggregation_ns,total_ns\n"
            "0,1,10,20,30,40,50,150\n"
        )
        stderr = (
            "selected_isa iq2_xxs=ssse3 iq4_nl=ssse3\n"
            "parity_max_abs gate_up=0 situ=0 down=0 weighted=0 output=0\n"
            "peak_rss_kib=123 repeats=1 warmups=2 routes_per_iteration=64 "
            "tokens_per_iteration=8\n"
            "measured_process_cpu_ns=100 measured_wall_ns=200 worker_threads=2\n"
        )
        parsed = SCALING.parse_native(stdout, stderr)
        self.assertEqual(parsed["worker_threads"], 2)
        self.assertEqual(parsed["selected_isa"]["iq4_nl"], "ssse3")
        self.assertEqual(parsed["stages_ns"]["total_ns"], 150)

    def test_parses_persistent_worker_mode(self):
        stdout = (
            "iteration,cpu,gate_up_ns,situ_ns,down_ns,weighting_ns,aggregation_ns,total_ns\n"
            "0,1,10,20,30,40,50,150\n"
        )
        stderr = (
            "worker_mode=pool\n"
            "selected_isa iq2_xxs=ssse3 iq4_nl=ssse3\n"
            "parity_max_abs gate_up=0 situ=0 down=0 weighted=0 output=0\n"
            "peak_rss_kib=123 repeats=1 warmups=2 routes_per_iteration=64 "
            "tokens_per_iteration=8\n"
            "measured_process_cpu_ns=100 measured_wall_ns=200 worker_threads=2\n"
        )
        self.assertEqual(SCALING.parse_native(stdout, stderr)["worker_mode"], "pool")

    def test_rejects_parity_failure(self):
        stdout = (
            "iteration,cpu,gate_up_ns,situ_ns,down_ns,weighting_ns,aggregation_ns,total_ns\n"
            "0,1,10,20,30,40,50,150\n"
        )
        stderr = (
            "selected_isa iq2_xxs=ssse3 iq4_nl=ssse3\n"
            "parity_max_abs gate_up=0.01 situ=0 down=0 weighted=0 output=0\n"
            "peak_rss_kib=123 repeats=1 warmups=2 routes_per_iteration=64 "
            "tokens_per_iteration=8\n"
            "measured_process_cpu_ns=100 measured_wall_ns=200 worker_threads=2\n"
        )
        with self.assertRaisesRegex(ValueError, "parity gate"):
            SCALING.parse_native(stdout, stderr)

    def test_summarizes_median_and_mad(self):
        samples = []
        for duration in (100.0, 110.0, 120.0):
            samples.append(
                {
                    "stages_ns": {
                        "gate_up_ns": duration / 2,
                        "situ_ns": 0,
                        "down_ns": duration / 2,
                        "weighting_ns": 0,
                        "aggregation_ns": 0,
                        "total_ns": duration,
                    },
                    "cpu_equivalent_cores": 1.5,
                    "selected_isa": {"iq2_xxs": "ssse3", "iq4_nl": "ssse3"},
                    "peak_rss_kib": 100,
                    "parity_max_abs": {
                        "gate_up": 0.0,
                        "situ": 0.0,
                        "down": 0.0,
                        "weighted": 0.0,
                        "output": 0.0,
                    },
                }
            )
        result = SCALING.summarize(samples)
        self.assertEqual(result["stages"]["total_ns"]["median_ns"], 110.0)
        self.assertEqual(result["stages"]["total_ns"]["mad_ns"], 10.0)
        self.assertAlmostEqual(result["routes_per_second"], 64e9 / 110.0)

    def test_summarizes_interleaved_pair_speedups(self):
        result = SCALING.summarize_pairs(
            [
                {
                    "speedup": 2.0,
                    "baseline_total_ns": 100.0,
                    "candidate_total_ns": 50.0,
                    "selected_isa": {"iq2_xxs": "ssse3", "iq4_nl": "ssse3"},
                    "baseline_process_wall_ns": 120,
                    "candidate_process_wall_ns": 80,
                },
                {
                    "speedup": 2.2,
                    "baseline_total_ns": 110.0,
                    "candidate_total_ns": 50.0,
                    "selected_isa": {"iq2_xxs": "ssse3", "iq4_nl": "ssse3"},
                    "baseline_process_wall_ns": 130,
                    "candidate_process_wall_ns": 85,
                },
                {
                    "speedup": 1.8,
                    "baseline_total_ns": 90.0,
                    "candidate_total_ns": 50.0,
                    "selected_isa": {"iq2_xxs": "ssse3", "iq4_nl": "ssse3"},
                    "baseline_process_wall_ns": 110,
                    "candidate_process_wall_ns": 75,
                },
            ]
        )
        self.assertEqual(result["median_speedup"], 2.0)
        self.assertAlmostEqual(result["speedup_mad"], 0.2)
        self.assertEqual(result["median_candidate_process_wall_ns"], 80)
        self.assertAlmostEqual(result["median_process_wall_speedup"], 120 / 80)


if __name__ == "__main__":
    unittest.main()
