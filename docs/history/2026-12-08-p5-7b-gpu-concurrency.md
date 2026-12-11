# P5.7b.4 — Two-process GPU request concurrency probe

Three matched pairs compared two serial requests with the same two Qwen3-0.6B Q8_0 requests launched simultaneously on the UUID-pinned V100 GPU1. Each request used one host thread, context 512, greedy sampling and a 32-token generation cap. The fixed coding prompt returned the same complete 14-token answer on all twelve executions.

| Mode | Median pair wall time | Range | Aggregate output rate | Median per-request wall time |
|---|---:|---:|---:|---:|
| Serial | 0.859 s | 0.858–0.876 s | 32.59 tok/s | 0.420 s |
| Concurrent, two CLI processes | 0.714 s | 0.710–0.729 s | 39.23 tok/s | 0.690 s |

Concurrent execution improved aggregate output rate by 1.204× while per-request completion latency increased by about 64%. These wall times include process and model initialization. The result shows a small throughput gain for this fixed short request; it does not establish server batching, request scheduling, broad concurrency scaling, or an optimal setting.

## Device state and isolation

The runner acquired `/home/mkinney/LLM/.gpu.lock`, exposed only GPU1 UUID `GPU-027a17b6-6c89-5218-6011-b90f4980362d` through `CUDA_VISIBLE_DEVICES`, and refused to start if GPU1 already held more than 512 MiB. GPU0 was excluded from the CUDA environment. Its before/after snapshot and compute-process list were identical: the existing hosted llama-server PID 1164 retained 14,889 MiB. The process was not stopped or modified.

Eight one-second `nvidia-smi dmon` samples recorded GPU1 maximum 139 W, 48 C, 87% SM utilization and 19% memory utilization against the configured 150 W limit. GPU1 had 0 MiB allocated before and after the run. This bounded run does not resolve the historical P0.7 188 W sample or authorize sustained/dual-GPU load.

## Identity and limitations

- Runtime: pinned `llm.asm` Volta build from source commit `698fb32`; binary SHA-256 is recorded in the manifest and matches the prior P2.13h/P5.7b GPU binary.
- Model: Qwen3-0.6B Q8_0, pinned model SHA-256 in the manifest; no adapter.
- Workload: independent CLI processes, not a server or batched execution path.
- The result is not Inkling or Qwen4 inference. Inkling has not been run on GPU0; at the time of this capture GPU0 was occupied by the hosted Qwen4 server.

## Evidence and validation

- [Machine-readable manifest and raw run artifacts](evidence/2026-12-08-p5-7b-gpu-concurrency/)
- [Reproducible T5500 runner](../../scripts/benchmark_p5_7b_gpu_concurrency.sh)
- [Deterministic evidence checks](../../scripts/test_p5_7b_workload_evidence.py)
- Validation: `make test-p5-7b-workload-evidence`, `bash -n scripts/benchmark_p5_7b_gpu_concurrency.sh`, and `git diff --check`.

P5.7b remains open for representative natural-text long-context comparisons, broader quality and workload classes, server batching/scheduling, and repeatability across broader load conditions.
