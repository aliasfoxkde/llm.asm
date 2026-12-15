#!/usr/bin/env python3
"""Smoke-test dispatch metadata in baseline and paired CPU manifests."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

SCRIPTS = pathlib.Path(__file__).parent
FEATURES = "SSE4.2=1 AVX=1 AVX2=1 FMA=1 F16C=1 OSXSAVE=1 AVX_STATE=1 AVX2_USABLE=1"
REPORT = (
    "vendor=GenuineIntel\nfamily=6\nmodel=183\nfeatures: "
    + FEATURES
    + "\nselected_kernel_family=AVX2_Q8\n"
)
FAKE_BINARY = f"""#!/usr/bin/env python3
import sys
if "--cpu-info" in sys.argv:
    print({REPORT!r}, end="")
else:
    print("prefill: 1 tok in 1.0 ms (1000.0 tok/s)", file=sys.stderr)
    print("decode: 1 tok in 1.0 ms (1000.0 tok/s", file=sys.stderr)
    print("GEN_TOKENS:123", file=sys.stderr)
"""


class CpuBenchmarkDispatchManifestTest(unittest.TestCase):
    binary: Any
    cpu: Any
    model_a: Any
    model_b: Any
    root: Path
    temp: Any

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.temp.name)
        self.binary = self.root / "fake-llm"
        self.binary.write_text(FAKE_BINARY)
        self.binary.chmod(self.binary.stat().st_mode | 0o111)
        self.model_a = self.root / "model-a"
        self.model_b = self.root / "model-b"
        self.model_a.write_bytes(b"model-a")
        self.model_b.write_bytes(b"model-b")
        self.cpu = str(min(os.sched_getaffinity(0)))

    def tearDown(self):
        self.temp.cleanup()

    def run_script(self, name: str, args: list[str]):
        subprocess.run(
            [sys.executable, str(SCRIPTS / name), *args],
            cwd=self.root,
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def assert_dispatch_manifest(self, path: pathlib.Path):
        manifest = json.loads(path.read_text())
        dispatch = manifest["cpu_dispatch"]
        self.assertEqual(dispatch["selected_kernel_family"], "AVX2_Q8")
        self.assertEqual(dispatch["vendor"], "GenuineIntel")
        self.assertIn("selected_kernel_family=AVX2_Q8", dispatch["raw_output"])

    def test_baseline_manifest_includes_raw_and_parsed_dispatch(self):
        output = self.root / "baseline.json"
        self.run_script(
            "bench_cpu_baseline.py",
            [
                "--bin",
                str(self.binary),
                "--model",
                str(self.model_a),
                "--output",
                str(output),
                "--policy",
                f"single={self.cpu}",
                "--threads",
                "1",
                "--repetitions",
                "1",
                "--warmups",
                "0",
                "--prompt-token-ids",
                "1",
                "--generation-tokens",
                "1",
            ],
        )
        self.assert_dispatch_manifest(output)

    def test_paired_manifest_keeps_schema_and_adds_dispatch(self):
        output = self.root / "paired.json"
        self.run_script(
            "bench_cpu_compare.py",
            [
                "--bin",
                str(self.binary),
                "--candidate",
                f"a={self.model_a}",
                "--candidate",
                f"b={self.model_b}",
                "--output",
                str(output),
                "--run-id",
                "fixture",
                "--source-commit",
                "fixture",
                "--backend",
                "test",
                "--policy",
                f"single={self.cpu}",
                "--threads",
                "1",
                "--repetitions",
                "1",
                "--warmups",
                "0",
                "--prompt-token-ids",
                "1",
                "--generation-tokens",
                "1",
            ],
        )
        self.assert_dispatch_manifest(output)
        self.assertEqual(
            json.loads(output.read_text())["schema"], "llm.asm.cpu-paired-benchmark.v1"
        )


if __name__ == "__main__":
    unittest.main()
