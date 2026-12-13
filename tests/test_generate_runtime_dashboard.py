#!/usr/bin/env python3
"""Tests for the P5.9 runtime dashboard generator."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from generate_runtime_dashboard import (  # noqa: E402
    collect_dashboard_data,
    generate_runtime_dashboard,
    parse_calibration,
    parse_search,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class ParseCalibrationTest(unittest.TestCase):
    def test_parses_real_calibration_artifact(self):
        path = (
            REPO_ROOT
            / "docs/history/evidence/2026-12-08-p4-4-first-run-calibration-t5500/final/calibration.json"
        )
        self.assertTrue(path.exists(), "expected calibration artifact")
        rows = parse_calibration(path, REPO_ROOT)
        self.assertGreater(len(rows), 0)
        for m in rows:
            self.assertIn(m.backend, ("cpu", "cuda-volta", "cuda-sm80"))
            self.assertTrue(m.source.endswith("calibration.json"))

    def test_missing_file_returns_empty(self):
        self.assertEqual(parse_calibration(REPO_ROOT / "nope.json", REPO_ROOT), [])


class ParseSearchTest(unittest.TestCase):
    def test_parses_real_search_artifact(self):
        path = REPO_ROOT / "docs/history/evidence/2026-12-09-p4-9b2-t5500-cpu/result/search.json"
        self.assertTrue(path.exists(), "expected search artifact")
        rows = parse_search(path, REPO_ROOT)
        self.assertGreater(len(rows), 0)
        for m in rows:
            self.assertTrue(m.valid)
            self.assertTrue(m.source.endswith("search.json"))


class CollectDataTest(unittest.TestCase):
    def test_collects_from_repo_evidence(self):
        data = collect_dashboard_data(REPO_ROOT)
        self.assertGreater(len(data.measurements), 0)
        self.assertGreater(len(data.artifacts), 0)
        # Every measurement must carry provenance.
        for m in data.measurements:
            self.assertTrue(m.source)
            self.assertTrue(m.captured_at)


class GenerateDashboardTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def test_dashboard_generated(self):
        summary = generate_runtime_dashboard(REPO_ROOT, self.tmp)
        self.assertGreater(summary["measurements"], 0)
        self.assertTrue((self.tmp / "index.html").exists())

    def test_no_mock_metrics_presented_as_live(self):
        generate_runtime_dashboard(REPO_ROOT, self.tmp)
        content = (self.tmp / "index.html").read_text()
        # The dashboard must explicitly disclaim live telemetry.
        self.assertIn("not live telemetry", content.lower())
        # It must not claim to be a live monitor.
        self.assertNotIn("live monitor reading", content.replace("not a live monitor reading", ""))

    def test_deterministic_output(self):
        generate_runtime_dashboard(REPO_ROOT, self.tmp)
        first = (self.tmp / "index.html").read_text()
        generate_runtime_dashboard(REPO_ROOT, self.tmp)
        second = (self.tmp / "index.html").read_text()
        self.assertEqual(first, second)

    def test_empty_repo_produces_valid_page(self):
        empty = Path(self._tmp.name) / "empty"
        (empty / "docs/history/evidence").mkdir(parents=True)
        summary = generate_runtime_dashboard(empty, self.tmp / "out")
        self.assertEqual(summary["measurements"], 0)
        self.assertTrue((self.tmp / "out" / "index.html").exists())


if __name__ == "__main__":
    unittest.main()
