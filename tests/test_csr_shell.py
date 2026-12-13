#!/usr/bin/env python3
"""Tests for the P7.14 CSR shell assets."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

CSR = Path(__file__).resolve().parent.parent / "site" / "csr"


class CsrShellTest(unittest.TestCase):
    def test_required_assets_exist(self):
        for rel in (
            "index.html",
            "manifest.json",
            "service-worker.js",
            "assets/js/app.js",
            "assets/css/app.css",
        ):
            self.assertTrue((CSR / rel).exists(), rel)

    def test_manifest_is_valid_json_with_required_fields(self):
        manifest = json.loads((CSR / "manifest.json").read_text())
        for field in ("name", "short_name", "start_url", "display"):
            self.assertIn(field, manifest)
        self.assertEqual(manifest["start_url"], "./")

    def test_shell_references_assets_with_relative_paths(self):
        html = (CSR / "index.html").read_text()
        self.assertIn('href="assets/css/app.css"', html)
        self.assertIn('src="assets/js/app.js"', html)
        self.assertIn('href="manifest.json"', html)
        # No absolute /csr/ paths that break subpath hosting.
        self.assertNotIn('"/csr/', html)

    def test_app_js_uses_safe_dom_writes(self):
        js = (CSR / "assets/js/app.js").read_text()
        # Strip comments before checking for unsafe DOM writes.
        code = "\n".join(
            line for line in js.splitlines() if not line.strip().startswith(("*", "/*", "//"))
        )
        self.assertIn("textContent", code)
        self.assertNotIn("innerHTML", code)

    def test_service_worker_scopes_to_same_origin_get(self):
        sw = (CSR / "service-worker.js").read_text()
        self.assertIn("self.location.origin", sw)
        self.assertIn('event.request.method !== "GET"', sw)

    def test_service_worker_caches_shell_assets(self):
        sw = (CSR / "service-worker.js").read_text()
        for asset in ("./index.html", "./assets/js/app.js", "./assets/css/app.css"):
            self.assertIn(asset, sw)


if __name__ == "__main__":
    unittest.main()
