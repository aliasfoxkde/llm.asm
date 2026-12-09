#!/usr/bin/env python3
"""Integration tests for the bounded CPU calibration adapter."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from bounded_cpu_calibration import main
from runtime_config_cli import canonical_digest


class BoundedCpuCalibrationTests(unittest.TestCase):
    def test_preflighted_candidates_run_search_and_keep_raw_logs(self) -> None:
        evidence = ROOT / "docs/history/evidence"
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            model_file = directory / "fixture.asmbin"
            model_file.write_bytes(b"bounded calibration fixture")
            model_sha = hashlib.sha256(model_file.read_bytes()).hexdigest()
            model = json.loads(
                (evidence / "2026-12-08-p5-2-model-fingerprint-qwen3.json").read_text()
            )
            model["model"]["weights"][0]["sha256"] = model_sha
            model["fingerprints"]["model_sha256"] = canonical_digest(model["model"])
            model["fingerprints"]["runtime_contract_sha256"] = canonical_digest(
                {
                    "model_sha256": model["fingerprints"]["model_sha256"],
                    "runtime_contract": model["runtime_contract"],
                }
            )
            model_path = directory / "model.json"
            model_path.write_text(json.dumps(model))
            binary = directory / "fake-runtime"
            binary.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "threads = int(sys.argv[sys.argv.index('-t') + 1])\n"
                "print('GEN_TOKENS:7,8')\n"
                "print(f'[asm-llm] prefill: 2 tok in 1 ms ({threads * 10}.00 tok/s)')\n"
                "print(f'[asm-llm] decode : 2 tok in 1 ms ({threads * 8}.00 tok/s)')\n"
            )
            binary.chmod(0o755)
            candidates_path = directory / "candidates.json"
            candidates_path.write_text(
                json.dumps(
                    {
                        "candidates": [
                            {
                                "candidate_id": "cpu-1",
                                "stage": 0,
                                "threads": 1,
                                "estimated_seconds": 1.0,
                            },
                            {
                                "candidate_id": "cpu-invalid",
                                "stage": 0,
                                "threads": 0,
                                "estimated_seconds": 1.0,
                            },
                            {
                                "candidate_id": "cpu-too-many",
                                "stage": 0,
                                "threads": 13,
                                "estimated_seconds": 1.0,
                            },
                            {
                                "candidate_id": "cpu-2",
                                "stage": 1,
                                "threads": 2,
                                "parent_id": "cpu-1",
                                "estimated_seconds": 1.0,
                            },
                        ],
                    }
                )
            )
            output = directory / "result"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = main(
                    [
                        "--config",
                        str(evidence / "2026-12-08-p5-1-runtime-config-cpu.json"),
                        "--hardware",
                        str(
                            evidence
                            / "2026-12-08-p2-13h-t5500-current-source/hardware-fingerprint-current-source.json"
                        ),
                        "--model-fingerprint",
                        str(model_path),
                        "--model-file",
                        str(model_file),
                        "--cpu-binary",
                        str(binary),
                        "--candidates",
                        str(candidates_path),
                        "--prompt-ids",
                        "1,2",
                        "--context-tokens",
                        "256",
                        "--max-new-tokens",
                        "2",
                        "--budget-seconds",
                        "20",
                        "--max-probes",
                        "10",
                        "--repeats",
                        "2",
                        "--output",
                        str(output),
                    ]
                )

            result = json.loads(stdout.getvalue())

            self.assertEqual(code, 0)
            self.assertEqual(result["status"], "complete")
            self.assertEqual(
                [
                    (item["candidate_id"], item["repeat_index"])
                    for item in result["observations"]
                ],
                [("cpu-1", 0), ("cpu-1", 1), ("cpu-2", 0), ("cpu-2", 1)],
            )
            self.assertEqual(result["candidates"][1]["preflight"]["status"], "invalid")
            self.assertEqual(
                result["candidates"][2]["preflight"]["status"], "ineligible"
            )
            self.assertEqual(result["best_candidate_id"], "cpu-2")
            self.assertEqual(len(list(output.glob("probe-*.log"))), 4)
            self.assertTrue((output / "search.json").is_file())


if __name__ == "__main__":
    unittest.main()
