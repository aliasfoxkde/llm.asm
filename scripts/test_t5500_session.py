#!/usr/bin/env python3
"""Deterministic tests for t5500_session.py parsing and safety logic."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t5500_session


class T5500SessionTests(unittest.TestCase):
    def test_parses_smi_rows(self) -> None:
        output = (
            "Tesla V100-SXM2-16GB, GPU-027a17b6-6c89-5218-6011-b90f4980362d, "
            "16384 MiB, 0 MiB, 41, 0 %, 24.96 W, 150.00 W\n"
            "Tesla V100-SXM2-16GB, GPU-abc, 16384 MiB, 14889 MiB, 79, 38 %, "
            "135.95 W, 150.00 W\n"
        )
        rows = t5500_session.parse_smi_rows(output)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["uuid"], "GPU-027a17b6-6c89-5218-6011-b90f4980362d")
        self.assertEqual(rows[0]["memory.used"], "0 MiB")
        self.assertEqual(rows[1]["power.draw"], "135.95 W")

    def test_skips_malformed_rows(self) -> None:
        output = (
            "garbage line\nTesla V100-SXM2-16GB, GPU-x, 16384 MiB, 0 MiB, 41, 0 %, 25 W, 150 W\n"
        )
        rows = t5500_session.parse_smi_rows(output)
        self.assertEqual(len(rows), 1)

    def test_safety_thresholds_are_conservative(self) -> None:
        # Abort thresholds must sit above the configured cap but below the
        # module's 300 W nominal rating, and temperature below 90 C.
        self.assertGreater(t5500_session.POWER_ABORT_W, t5500_session.POWER_LIMIT_W)
        self.assertLess(t5500_session.POWER_ABORT_W, 300.0)
        self.assertLess(t5500_session.TEMP_ABORT_C, 90.0)

    def test_gpu1_uuid_is_pinned(self) -> None:
        self.assertEqual(
            t5500_session.GPU1_UUID,
            "GPU-027a17b6-6c89-5218-6011-b90f4980362d",
        )

    def test_services_include_all_three_background_units(self) -> None:
        self.assertIn("t5500-openai-frontdoor.service", t5500_session.SERVICES)
        self.assertIn("t5500-turbo-gpu0.service", t5500_session.SERVICES)
        self.assertIn("t5500-turbo-gpu1.service", t5500_session.SERVICES)


if __name__ == "__main__":
    unittest.main()
