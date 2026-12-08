# P4.4 — Bounded first-run calibration for the Qwen3 route

## Implementation and result

Added `scripts/first_run_calibration.py`. It preflights every CPU/GPU candidate before starting any model run, verifies the local model hash, enforces a total time budget, limits itself to explicitly supplied CPU thread counts and one GPU setting, holds a non-blocking exclusive GPU lock, and gives the child process only the selected GPU UUID. It saves raw logs, stable machine-readable results, and a versioned manual profile. It rejects unstable outputs and only selects a GPU candidate when its output tokens match the CPU candidates; failed parity falls back to a repeatable CPU profile. It never applies the profile to an inference process.

On T5500, the final calibrator completed in **43.441 seconds of a 120-second budget**. It compared the current Qwen3-0.6B Q8_0 route at CPU thread counts 1 and 6 with three GPU1 Volta repeats. All candidates generated the same eight greedy token IDs. The generated profile selects V100 GPU1, one host inference thread, context 256 and an eight-token output cap for this exact model and test workload.

| Candidate | Thread count | Prefill tok/s | Decode tok/s | Process CPU | Wall time |
|---|---:|---:|---:|---:|---:|
| SAFE_CPU | 1 | 1.02 | 0.75 | 99.9% | 30.85 s |
| SAFE_CPU, CPUs 0–5 | 6 | 3.40 | 3.30 | 424.1% | 8.61 s |
| V100 GPU1, Volta | 1 host thread, 3 repeats | median 567.68 (545.83–567.73) | median 484.88 (466.45–484.95) | 87–89% | 0.39–0.42 s per run |

The prior [current-source parity baseline](2026-12-08-p2-13h-t5500-current-source-baseline.md) compares all 151,936 prefill logits and reports sampled GPU memory/power/temperature. The calibrator itself does not sample live device telemetry; its output lists this limitation. The profile is a manually selected measured starting point, not an `Automatic` mode, a universal optimum, or a Qwen4/Inkling profile.

## Capability and safety evidence

The initial calibration attempt was rejected before launching probes because the then-current hardware/environment fingerprint had no tested Qwen3 CPU backend record. The current-source fingerprint was refreshed with the direct T5500 inventory and actual CPU/Volta binary hashes; both CPU and GPU preflights then passed. See the rejection record, refreshed fingerprint and preflight outputs under the evidence folders linked below.

GPU1 was idle before the final run, and the calibration held `/home/mkinney/LLM/.gpu.lock` for the GPU probes with only UUID `GPU-027a17b6-6c89-5218-6011-b90f4980362d` visible. GPU1 returned to 0 MiB afterward; the lock was free. **GPU0 was not free:** its existing hosted Qwen4 `llama-server` (PID 1164) remained active. At the post-run check it used 14,889 MiB, 97%, 135.38 W against its configured 150 W limit, and 82°C. The test never exposed or modified GPU0. P0.7 remains open for physical integration and prior power-sample reconciliation; this result covers bounded GPU1 only.

The profile is specific to Qwen3-0.6B Q8_0 SHA-256 `20b8484b...d1fd8`, the T5500 hardware fingerprint, the recorded source/runtime binaries, a 22-token fixed prompt and context 256. It does not establish Qwen4/Inkling support, broad workload quality, long-context behavior, concurrency, sustained safety or runtime profile application.

## Validation

- `make test-first-run-calibration` — 6 tests passed, including parsing, repeat summaries, profile generation, time-budget cancellation, and validation of the committed T5500 calibration/profile against their schemas.
- `make test-runtime-config` — 8 migration/schema and 11 CLI tests passed.
- `python3 scripts/test_hardware_fingerprint.py` — 7 tests passed, including refreshed snapshot digest/schema validation.
- `make docs-check` — passed.
- `python3 -m compileall -q scripts/first_run_calibration.py scripts/test_first_run_calibration.py scripts/runtime_config_cli.py scripts/test_runtime_config_cli.py` — passed.
- `git diff --check` — passed.

## Evidence

- [Calibration and profile formats](../formats/calibrated-profile-v1.md)
- [Final calibration manifest and generated profile](evidence/2026-12-08-p4-4-first-run-calibration-t5500/final/)
- [First attempted calibration rejection](evidence/2026-12-08-p2-13h-t5500-current-source/initial-preflight-rejection.json)
- [Refreshed T5500 fingerprint and CPU/GPU preflight](evidence/2026-12-08-p2-13h-t5500-current-source/)
- [Current-source CPU/GPU correctness and telemetry baseline](2026-12-08-p2-13h-t5500-current-source-baseline.md)
