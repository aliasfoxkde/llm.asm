#!/usr/bin/env python3
"""Tests for the P7.10 static benchmark explorer generator."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from generate_benchmark_explorer import (  # noqa: E402
    DISTRIBUTION_METRIC,
    _percentile,
    build_cohorts,
    generate_explorer,
)


def make_record(
    run_id: str,
    *,
    model: str = "qwen3-8b",
    backend: str = "cpu_simd",
    tps: float = 100.0,
    trust: str = "protocol-valid",
) -> dict:
    return {
        "run_id": run_id,
        "trust_label": trust,
        "trust_label_timestamp": "2026-12-09T13:00:00Z",
        "source_artifact": f"{run_id}.json",
        "validation_status": "passed",
        "manifest": {
            "schema_version": "llm.asm.public-run/v1",
            "run_id": run_id,
            "created_at": "2026-12-09T13:00:00Z",
            "protocol": {"id": "llm-asm-benchmark", "version": "1.0.0"},
            "suite": {"id": "b1-cpu-quantized", "version": "1.0.0", "scenario": "cpu_quantized"},
            "runtime": {
                "name": "llm.asm",
                "version": "1.0.0",
                "commit": "abc1234",
                "binary_sha256": "0" * 64,
                "build_profile": "native_tuned",
                "dirty_tree": False,
            },
            "model": {"id": model, "revision": "v1", "sha256": "1" * 64, "quantization": "q4_k_m"},
            "deployment": {"mode": "native_host", "backend": backend, "locality": "local"},
            "hardware": {
                "cpu": {"vendor": "Intel", "model": "i5-13600K", "isa": "avx2"},
                "memory_gib": 32,
            },
            "workload": {
                "input_tokens": 128,
                "requested_output_tokens": 128,
                "concurrency": 1,
                "warmups": 1,
                "repetitions": 3,
            },
            "measurements": [
                {
                    "metric": "prefill_time_ms",
                    "unit": "milliseconds",
                    "statistic": "median",
                    "value": 120.0,
                },
                {
                    "metric": DISTRIBUTION_METRIC,
                    "unit": "tokens/second",
                    "statistic": "median",
                    "value": tps,
                },
            ],
        },
    }


def make_dataset(records: list[dict]) -> dict:
    return {
        "dataset_version": "dataset-v1.0.0",
        "generated_at": "2026-12-13T00:00:00+00:00",
        "record_count": len(records),
        "records": records,
    }


class PercentileTest(unittest.TestCase):
    def test_percentile_interpolation(self):
        values = [10.0, 20.0, 30.0, 40.0]
        self.assertAlmostEqual(_percentile(values, 50), 25.0)
        self.assertAlmostEqual(_percentile(values, 0), 10.0)
        self.assertAlmostEqual(_percentile(values, 100), 40.0)

    def test_percentile_empty_and_single(self):
        self.assertEqual(_percentile([], 50), 0.0)
        self.assertEqual(_percentile([7.0], 99), 7.0)


class CohortTest(unittest.TestCase):
    def test_incompatible_records_do_not_merge(self):
        records = [
            make_record("a" * 64, model="qwen3-8b"),
            make_record("b" * 64, model="qwen3-4b"),
            make_record("c" * 64, backend="cuda_ptx"),
        ]
        cohorts = build_cohorts(records)
        self.assertEqual(len(cohorts), 3)
        keys = {tuple(c["key"]) for c in cohorts}
        self.assertEqual(len(keys), 3)

    def test_compatible_records_merge(self):
        records = [make_record(f"{i:0>64}") for i in range(4)]
        cohorts = build_cohorts(records)
        self.assertEqual(len(cohorts), 1)
        self.assertEqual(cohorts[0]["run_count"], 4)
        self.assertFalse(cohorts[0]["provisional"])

    def test_provisional_below_threshold(self):
        records = [make_record("a" * 64), make_record("b" * 64)]
        cohorts = build_cohorts(records)
        self.assertTrue(cohorts[0]["provisional"])
        self.assertEqual(cohorts[0]["run_count"], 2)

    def test_distribution_percentiles(self):
        records = [make_record(f"{i:0>64}", tps=float(10 * i)) for i in range(1, 5)]
        cohorts = build_cohorts(records)
        dist = cohorts[0]["distribution"]
        self.assertEqual(dist["n"], 4)
        self.assertAlmostEqual(dist["min"], 10.0)
        self.assertAlmostEqual(dist["max"], 40.0)
        self.assertAlmostEqual(dist["p50"], 25.0)


class GenerateExplorerTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def _generate(self, records):
        dataset_path = self.tmp / "dataset.json"
        dataset_path.write_text(json.dumps(make_dataset(records)))
        out = self.tmp / "site"
        summary = generate_explorer(dataset_path, out)
        return out, summary

    def test_structure_and_run_pages(self):
        records = [make_record("a" * 64), make_record("b" * 64)]
        out, summary = self._generate(records)
        self.assertTrue((out / "index.html").exists())
        self.assertTrue((out / "data" / "dataset.json").exists())
        self.assertTrue((out / "data" / "index.json").exists())
        for record in records:
            page = out / "runs" / record["run_id"] / "index.html"
            self.assertTrue(page.exists())
            content = page.read_text()
            self.assertIn(record["run_id"], content)
            self.assertIn("Reproduction", content)
            self.assertIn("abc1234", content)
        self.assertEqual(summary["records"], 2)
        self.assertEqual(summary["run_pages"], 2)

    def test_index_contains_filters_and_cohorts(self):
        records = [make_record("a" * 64)]
        out, _ = self._generate(records)
        content = (out / "index.html").read_text()
        for token in (
            "f-model",
            "f-quant",
            "f-cpu",
            "f-backend",
            "f-deploy",
            "f-trust",
            "f-input",
            "f-conc",
            "cohorts-table",
            "download-filtered",
            "provisional",
        ):
            self.assertIn(token, content)

    def test_deterministic_output(self):
        records = [make_record("a" * 64), make_record("b" * 64, tps=55.0)]
        out1, _ = self._generate(records)
        out2, _ = self._generate(records)
        for rel in (
            "index.html",
            "data/dataset.json",
            "data/index.json",
            f"runs/{records[0]['run_id']}/index.html",
        ):
            self.assertEqual((out1 / rel).read_bytes(), (out2 / rel).read_bytes())

    def test_html_escaping_of_run_id(self):
        # A hostile run_id is rejected at ingestion (path-traversal/XSS guard).
        evil = "<img src=x onerror=alert(1)>" + "c" * 40
        records = [make_record(evil)]
        with self.assertRaises(SystemExit):
            self._generate(records)

    def test_safe_run_id_renders_escaped(self):
        # A path-safe alphanumeric run_id renders without breaking HTML.
        safe = "abcdef" + "0123456789" * 4
        records = [make_record(safe)]
        out, _ = self._generate(records)
        content = (out / "index.html").read_text()
        self.assertIn(safe, content)

    def test_dataset_copied_verbatim(self):
        records = [make_record("a" * 64)]
        out, _ = self._generate(records)
        copied = json.loads((out / "data" / "dataset.json").read_text())
        self.assertEqual(copied["record_count"], 1)
        self.assertEqual(copied["records"][0]["run_id"], "a" * 64)


if __name__ == "__main__":
    unittest.main()
