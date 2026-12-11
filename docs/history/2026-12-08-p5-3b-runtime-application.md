# P5.3b/c — provenance-checked runtime profile application

**Status:** P5.3b and bounded P5.3c application checks complete for the pinned Qwen3-0.6B Q8_0 runtime on T5500; parent P5.3 remains partial. This evidence validates the runner on one CPU profile and one UUID-pinned Volta profile. It does not establish Inkling or Qwen4 runtime support, a sustained benchmark, or full live Automatic mode.

## Behavior

`scripts/runtime_config_runner.py` accepts an Automatic recommendation, exact calibration captures, hardware/model fingerprints, optional physical-gate values, runtime binary and prompt. It validates recommendation/profile/candidate identity, combined calibration digest, model and selected-binary hashes, offline capability eligibility and deterministic recommendation replay. Default behavior is a JSON launch plan.

With `--execute`, CPU execution checks live architecture, CPU model, captured ISA flags and allowed affinity. GPU execution checks exact selected UUID/model/compute capability/VRAM/driver, idle utilization and memory, no compute process, and the configured power limit; it obtains the caller-provided exclusive lock and repeats GPU checks under lock. The child sees only the selected GPU UUID (or empty `CUDA_VISIBLE_DEVICES` for CPU). It launches with an argv vector and no shell. The runner does not set clocks or power limits.

## T5500 target application results

Both runs used the pinned Qwen3-0.6B Q8_0 `.asmbin`, prompt `What is two plus two?`, context 256, 8 generated tokens, deterministic sampling (`temp=0`, seed 42). Both returned `Two plus two is **four**.` and exited 0 through the new runner.

| Route | Selected profile | Prefill | Decode | Wall time | Peak RSS | Result |
|---|---|---:|---:|---:|---:|---|
| CPU SAFE_CPU | 5 threads | 4.30 tok/s (18 tokens, 4190.70 ms) | 3.33 tok/s (8 tokens, 2099.48 ms) | 9.05 s | 634,624 KiB | completed |
| GPU1 V100 CC7.0 | 1 thread; UUID `GPU-027a17b6-6c89-5218-6011-b90f4980362d` | 533.88 tok/s (18 tokens, 33.72 ms) | 467.97 tok/s (8 tokens, 14.96 ms) | 3.21 s | 733,648 KiB | completed |

The CPU process received 360% CPU during its 9.05-second run. GPU1 `nvidia-smi dmon` sampled a peak 66% SM utilization, 3% memory utilization, 983 MiB framebuffer use, 64 W instantaneous power and 44°C. The configured GPU1 limit remained 150 W. These are short smoke measurements with an 8-token decode and are not stable throughput benchmarks.

GPU0 isolation checks before and after both runs recorded 14,889 MiB allocated, 0% utilization and 44.94 W; the same hosted `llama-server` PID 1164 (14,886 MiB process allocation) was present before and after. GPU1 returned to 0 MiB/0% after execution. No GPU0 workload was launched or modified.

## Validation and evidence

- `make test-runtime-config`: migration/config tests, 19 offline CLI tests and 5 runner tests passed.
- `python3 -m py_compile scripts/runtime_config_runner.py scripts/test_runtime_config_runner.py`: passed.
- `make docs-check` and `git diff --check`: passed after updating the records.
- [Runner](../../scripts/runtime_config_runner.py), [runner tests](../../scripts/test_runtime_config_runner.py), and [runtime config contract](../formats/runtime-config-v1.md).
- Raw target output, timing, GPU snapshots, process lists and dmon samples: [evidence directory](evidence/2026-12-08-p5-3b-runtime-application/).

## Remaining boundary

P5.3b/c acceptance covers only application of the recorded Qwen3 CPU and Volta recommendations through this runner. Parent P5.3 remains open: caller-supplied snapshots and physical-gate attestations remain a limitation, and a complete live Automatic-mode workflow is not yet implemented. This work does not qualify P0.7, authorize stress/dual-GPU testing, or add Qwen4/Inkling support.
