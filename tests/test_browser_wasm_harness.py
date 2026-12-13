#!/usr/bin/env python3
"""Tests for the P7.16 browser WASM/WebGPU feasibility harness.

The harness is a static page; these tests validate its structure and the
measurement methodology without a browser.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

HARNESS = Path(__file__).resolve().parent.parent / "tests" / "browser-wasm-webgpu" / "index.html"


class BrowserHarnessTest(unittest.TestCase):
    def setUp(self):
        self.html = HARNESS.read_text()

    def test_harness_exists(self):
        self.assertTrue(HARNESS.exists())

    def test_covers_required_measurement_areas(self):
        # Model size / memory / throughput / browser support per the design doc.
        for area in ("WebAssembly", "WebGPU", "memory", "throughput", "User agent"):
            self.assertIn(area, self.html, area)

    def test_wasm_minimal_module_bytes_present(self):
        # The harness must embed a valid minimal WASM module (magic + version).
        self.assertIn("0x00, 0x61, 0x73, 0x6d", self.html)

    def test_results_exportable_as_json(self):
        self.assertIn("browser-feasibility-results.json", self.html)
        self.assertIn("JSON.stringify", self.html)

    def test_no_unsafe_dom_writes_with_data(self):
        # innerHTML is only used to clear rows (""), never with data.
        for match in re.finditer(r"innerHTML\s*=\s*(.+)", self.html):
            self.assertIn('""', match.group(1))

    def test_scope_note_present(self):
        # The harness must not claim to run llm.asm inference.
        self.assertIn("does not run llm.asm inference", self.html)


if __name__ == "__main__":
    unittest.main()
