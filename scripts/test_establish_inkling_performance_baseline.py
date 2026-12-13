#!/usr/bin/env python3
"""Deterministic tests for performance baselines."""

from __future__ import annotations

import unittest

from establish_inkling_performance_baseline import (
    BenchmarkResult,
    BenchmarkSample,
    PerformanceBaseline,
    benchmark_decode,
    benchmark_latency,
    benchmark_memory_rss,
    benchmark_prefill,
    benchmark_prompt_processing,
    establish_baseline,
)


class PerformanceBaselineTest(unittest.TestCase):
    def test_benchmark_prompt_processing(self) -> None:
        result = benchmark_prompt_processing([1, 2, 3, 4, 5], repetitions=3)
        self.assertEqual(result.metric, "prompt_processing")
        self.assertEqual(result.unit, "tokens/s")
        self.assertEqual(len(result.samples), 3)
        self.assertGreater(result.mean, 0)
        self.assertGreaterEqual(result.median, 0)
        self.assertGreaterEqual(result.std_dev, 0)

    def test_benchmark_prefill(self) -> None:
        result = benchmark_prefill(100, repetitions=3)
        self.assertEqual(result.metric, "prefill")
        self.assertEqual(result.unit, "tokens/s")
        self.assertEqual(len(result.samples), 3)
        self.assertGreater(result.mean, 0)

    def test_benchmark_decode(self) -> None:
        result = benchmark_decode(50, repetitions=3)
        self.assertEqual(result.metric, "decode")
        self.assertEqual(result.unit, "tokens/s")
        self.assertEqual(len(result.samples), 3)
        self.assertGreater(result.mean, 0)

    def test_benchmark_memory_rss(self) -> None:
        result = benchmark_memory_rss(repetitions=3)
        self.assertEqual(result.metric, "memory_rss")
        self.assertEqual(result.unit, "MB")
        self.assertEqual(len(result.samples), 3)
        self.assertGreater(result.mean, 0)

    def test_benchmark_latency(self) -> None:
        result = benchmark_latency(repetitions=3)
        self.assertEqual(result.metric, "latency")
        self.assertEqual(result.unit, "ms")
        self.assertEqual(len(result.samples), 3)
        self.assertGreaterEqual(result.mean, 0)

    def test_establish_baseline(self) -> None:
        baseline = establish_baseline("test-cpu", repetitions=3)
        self.assertEqual(baseline.cpu_target, "test-cpu")
        self.assertEqual(baseline.repetitions, 3)
        self.assertEqual(len(baseline.results), 5)
        self.assertIn("timestamp", baseline.provenance)

    def test_baseline_result_statistics(self) -> None:
        result = benchmark_prompt_processing([1, 2, 3], repetitions=5)
        self.assertGreaterEqual(result.max, result.mean)
        self.assertGreaterEqual(result.mean, result.min)
        self.assertGreaterEqual(result.median, result.min)
        self.assertLessEqual(result.median, result.max)

    def test_baseline_samples_have_timestamps(self) -> None:
        result = benchmark_decode(10, repetitions=3)
        for sample in result.samples:
            self.assertGreater(sample.timestamp, 0)
            self.assertEqual(sample.metric, "decode")


if __name__ == "__main__":
    unittest.main()