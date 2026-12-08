# P5.3a — deterministic offline profile recommendation

**Status:** complete for the offline recommendation subtask; parent P5.3 remains partial.

## Implementation

`runtime_config_cli.py recommend` combines calibration captures only when the hardware digest, model file/fingerprint digests, prompt token IDs, context and output cap agree. It checks the installed model and runtime binary hashes, recomputes the repeated-run median/range and balanced score, requires stable generated IDs and CPU/GPU token parity, then re-runs capability and physical-gate validation for each candidate. It returns a suggested config and an auditable list of rejected candidates. It never loads a model, starts inference, probes hardware, or applies settings.

CPU affinity is not part of runtime-config v1. The recommender therefore excludes CPU measurements made with explicit affinity rather than silently dropping that setting. A T5500 CPU alias mismatch was fixed: its fingerprint calls the tested backend `cpu-inkling-operator`, while the Fedora fingerprint calls it `cpu`; both names now resolve to the supported CPU route.

## T5500 replay

The replay used the pinned Qwen3-0.6B Q8_0 `.asmbin`, the recorded T5500 hardware/model fingerprints, exact CPU and Volta executable hashes, and matching P4.4/P4.5a calibration files. The request shape was 22 fixed prompt tokens, context 256 and 8 generated tokens. The selection step itself was offline and did not run an inference benchmark.

| Available route | Recommendation | Historical calibration medians | Balanced score |
|---|---|---:|---:|
| GPU1 UUID visible; P0.7 bounded gate supplied | `cuda-volta`, 1 thread | 567.68 prefill / 484.88 decode tok/s | 524.6491 |
| No GPU visible | CPU, 5 threads, no affinity | 3.87 prefill / 2.96 decode tok/s | 3.3846 |

The Volta result is byte-identical across two invocations. CPU fallback selects the unpinned five-thread capture. Pinned captures (affinity `0-5`) are explicitly rejected as unrepresentable. Scores summarize old calibration runs and must not be read as newly measured throughput.

At the final passive snapshot, GPU1 was at 0 MiB, 0% utilization, 24.96 W and 40°C. GPU0 remained occupied by the hosted service at 14,889 MiB, 100% utilization, 131.60 W and 82°C; it was not selected or modified. See [snapshot](evidence/2026-12-08-p5-3a-t5500-recommendation/gpu-snapshot-after.txt), [GPU recommendation](evidence/2026-12-08-p5-3a-t5500-recommendation/gpu-recommendation.json), its [repeat](evidence/2026-12-08-p5-3a-t5500-recommendation/gpu-recommendation-repeat.json), and [CPU fallback](evidence/2026-12-08-p5-3a-t5500-recommendation/cpu-recommendation.json).

## Validation and remaining boundary

`make test-runtime-config`, `make docs-check`, Python bytecode compilation, and `git diff --check` pass. The command-line tests cover determinism, CPU fallback, gate/visibility failures, mismatched outputs, stale identities, multi-capture merge and affinity rejection. Runtime application, live hardware discovery, Qwen4, Inkling, other workload classes, and interactive Automatic mode are not implemented by this subtask.
