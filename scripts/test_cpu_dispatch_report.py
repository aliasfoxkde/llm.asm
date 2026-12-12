#!/usr/bin/env python3
"""Fixtures for CPU dispatch report parsing and subprocess capture."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from cpu_dispatch_report import (
    CpuDispatchReportError,
    collect_cpu_dispatch_report,
    parse_cpu_dispatch_report,
)


FEATURES = "SSE4.2=1 AVX=1 AVX2=1 FMA=1 F16C=1 OSXSAVE=1 AVX_STATE=1 AVX2_USABLE=1"
OPTIMIZED = (
    "vendor=GenuineIntel\nfamily=6\nmodel=183\nfeatures: "
    + FEATURES
    + "\nselected_kernel_family=AVX2_Q8\n"
)
SAFE = (
    "vendor=GenuineIntel\nfamily=6\nmodel=44\nfeatures: "
    + FEATURES
    + "\nselected_kernel_family=SCALAR_Q8_SAFE\n"
    "execution_backend=SCALAR_SAFE (baseline CPU fallback)\n"
)


class CpuDispatchReportTest(unittest.TestCase):
    def test_optimized_report(self):
        report = parse_cpu_dispatch_report(OPTIMIZED)
        self.assertEqual(report["vendor"], "GenuineIntel")
        self.assertEqual((report["family"], report["model"]), (6, 183))
        self.assertTrue(report["features"]["AVX2_USABLE"])
        self.assertEqual(report["selected_kernel_family"], "AVX2_Q8")
        self.assertIsNone(report["execution_backend"])
        self.assertEqual(report["raw_output"], OPTIMIZED)

    def test_safe_cpu_report(self):
        report = parse_cpu_dispatch_report(SAFE)
        self.assertTrue(
            report["features"]["AVX2_USABLE"]
        )  # host capability is independent of build
        self.assertEqual(report["selected_kernel_family"], "SCALAR_Q8_SAFE")
        self.assertEqual(report["execution_backend"], "SCALAR_SAFE (baseline CPU fallback)")

    def test_malformed_and_unsupported_reports_reject(self):
        for report in (
            "",
            OPTIMIZED.replace("model=183\n", "model=bad\n"),
            OPTIMIZED.replace("AVX2_USABLE=1", "AVX2_USABLE=yes"),
            OPTIMIZED.replace("selected_kernel_family=AVX2_Q8", "selected_kernel_family=AVX512_Q8"),
            OPTIMIZED + "selected_kernel_family=AVX2_Q8\n",
        ):
            with self.subTest(report=report), self.assertRaises(CpuDispatchReportError):
                parse_cpu_dispatch_report(report)

    def test_collector_invokes_binary_info_route(self):
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "fake-llm"
            binary.write_text("#!/bin/sh\nprintf '%s' '" + OPTIMIZED.replace("'", "'\\''") + "'\n")
            binary.chmod(binary.stat().st_mode | 0o111)
            report = collect_cpu_dispatch_report(binary)
        self.assertEqual(report["selected_kernel_family"], "AVX2_Q8")

    def test_collector_fails_closed_when_binary_rejects(self):
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "unsupported"
            binary.write_text("#!/bin/sh\nexit 2\n")
            binary.chmod(binary.stat().st_mode | 0o111)
            with self.assertRaises(CpuDispatchReportError):
                collect_cpu_dispatch_report(binary)


if __name__ == "__main__":
    unittest.main()
