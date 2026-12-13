#!/usr/bin/env python3
"""Tests for the P7.13 marketing site generator."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from generate_marketing_site import _parse_features, generate_marketing_site  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


class ParseFeaturesTest(unittest.TestCase):
    def test_parses_real_features_md(self):
        rows = _parse_features(REPO_ROOT / "docs" / "FEATURES.md")
        self.assertGreater(len(rows), 5)
        statuses = {status for _, status, _ in rows}
        self.assertTrue(any(s.lower().startswith("supported") for s in statuses))


class GenerateMarketingSiteTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def test_all_pages_generated(self):
        summary = generate_marketing_site(REPO_ROOT, self.tmp)
        self.assertEqual(summary["pages"], 4)
        for rel in ("index.html", "docs/index.html", "downloads/index.html", "about/index.html"):
            self.assertTrue((self.tmp / rel).exists(), rel)

    def test_landing_has_no_unbacked_numbers(self):
        generate_marketing_site(REPO_ROOT, self.tmp)
        content = (self.tmp / "index.html").read_text()
        # No tok/s figures on the landing page: claims link to evidence instead.
        self.assertNotIn("tok/s", content)
        self.assertIn("benchmarks/", content)

    def test_support_labels_use_badges(self):
        generate_marketing_site(REPO_ROOT, self.tmp)
        about = (self.tmp / "about" / "index.html").read_text()
        self.assertIn("badge-supported", about)
        self.assertIn("badge-experimental", about)

    def test_deterministic(self):
        out2 = self.tmp / "site2"
        generate_marketing_site(REPO_ROOT, self.tmp)
        generate_marketing_site(REPO_ROOT, out2)
        for rel in ("index.html", "docs/index.html", "downloads/index.html", "about/index.html"):
            self.assertEqual((self.tmp / rel).read_bytes(), (out2 / rel).read_bytes())

    def test_missing_features_raises(self):
        empty = self.tmp / "empty"
        empty.mkdir()
        with self.assertRaises(FileNotFoundError):
            generate_marketing_site(empty, self.tmp / "out")


if __name__ == "__main__":
    unittest.main()
