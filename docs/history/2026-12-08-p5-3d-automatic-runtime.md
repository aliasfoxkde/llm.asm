# P5.3d — One-command live Automatic workflow

## Implementation

Added `scripts/automatic_runtime.py` to run the validated Qwen3 path end to end: bounded first-run calibration, deterministic recommendation from the new capture, then provenance-checked profile execution with a fresh live preflight. The command requires a new output directory, binds the config to the exact model path/hash, derives context/output limits from CLI arguments, and preserves each stage result. It executes by default; `--plan-only` records a plan without the final inference request. GPU calibration and application both use the shared lock and exact UUID. P4.4a/b checks reject an active compute process immediately and tolerate only a short telemetry settle interval after a probe exits.

## T5500 result

The workflow ran on `192.168.0.203`, targeting only GPU1 UUID `GPU-027a17b6-6c89-5218-6011-b90f4980362d`. It used the pinned Qwen3-0.6B Q8_0 artifact, context 256, eight generated tokens, CPU thread candidates 1/6, and three GPU repeats. All candidates generated identical token IDs; CPU/GPU parity passed. The workflow selected GPU1, then answered `Two plus two is **four**.` with exit 0.

| Candidate | Prefill median/range tok/s | Decode median/range tok/s | Process CPU | Wall time |
|---|---:|---:|---:|---:|
| CPU, 1 thread | 1.01 / 1.01 | 0.79 / 0.79 | 99.9% | 30.65 s |
| CPU, 6 threads | 4.80 / 4.80 | 3.78 / 3.78 | 550.9% | 6.46 s |
| V100 GPU1, 1 thread, 3 repeats | 557.11 / 513.65–558.50 | 484.17 / 467.52–484.92 | 87.7% on first run | 0.39–0.41 s per probe |

The final application request measured 499.70 tok/s prefill and 435.24 tok/s decode. One-second `nvidia-smi dmon` sampling recorded GPU1 maximum 55 W, 45°C and 919 MiB framebuffer; it missed SM-active intervals during these very short probes. GPU1 showed a brief 16% immediate post-run utilization sample with 0 MiB, then returned to 0%/0 MiB two seconds later. The shared lock was free. GPU0 remained byte-for-byte identical in before/after inventory: hosted PID 1164, 14,889 MiB, 0% utilization. No child process was given GPU0 visibility.

The binaries were the previously validated Qwen3 SAFE_CPU/Volta builds from source commit `698fb32`, with hashes pinned in the machine-readable [run manifest](evidence/2026-12-08-p5-3d-automatic-runtime/manifest.json). This validates the new orchestration against the existing supported runtime; these timings are not a latest-branch kernel baseline. The complete calibration, recommendation, application, telemetry and failed-attempt records are in the [evidence directory](evidence/2026-12-08-p5-3d-automatic-runtime/).

Two earlier attempts were preserved: the first rejected a mismatched workload setting before probing; the second completed one GPU probe and stopped when telemetry transiently remained high. P4.4b added bounded settling with immediate rejection for active compute processes. The successful repeated-probe run then passed all four live GPU checks.

## Validation and scope

- `make test-automatic-runtime` — stage/failure tests and archived evidence checks passed.
- `make test-runtime-config` and `make test-first-run-calibration` — passed.
- `make docs-check` and `git diff --check` — passed.
- P5.3 is complete for this validated Qwen3 workflow. This does not add Qwen4 or Inkling runtime support, broader workload coverage, server batching/scheduling, or multi-objective Custom scoring.
- P0.7 remains open for physical PSU/carrier/cable qualification. No stress or dual-GPU test was run.
