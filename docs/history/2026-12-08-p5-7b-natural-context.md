# P5.7b.5 — Natural-text long-context retrieval probe

A controlled natural-language maintenance memo was used to compare CPU and V100 GPU1 retrieval on Qwen3-0.6B Q8_0. The prompt contains 567 tokens, context limit was 1,024, and generation was greedy with a 16-token cap. The expected exact answer was `RIVER-4821`.

| Backend | Repeats | Prefill median | Decode median | Process wall median | CPU use | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| SAFE_CPU, five threads | 3 | 4.63 tok/s | 2.91 tok/s | 124.66 s | 476% | 758,656 KiB |
| Volta GPU1, one host thread | 3 | 525.57 tok/s | 370.67 tok/s | 1.49 s | 95% | 733,788 KiB |

All six runs exited successfully, generated seven output tokens, and returned the exact expected identifier. CPU and GPU outputs were byte-identical across repeats. Timings include process/model startup; only one synthetic memo retrieval task was measured, so this is not a broad quality score or general long-context benchmark.

## Device state and isolation

The runner acquired `/home/mkinney/LLM/.gpu.lock`, exposed only V100 GPU1 UUID `GPU-027a17b6-6c89-5218-6011-b90f4980362d`, and rejected a pre-existing GPU1 allocation over 512 MiB. GPU1 began at 0 MiB and returned to 0 MiB. Across 378 one-second samples, maximum GPU1 telemetry was 138 W, 49 C, 99% SM utilization and 42% memory utilization, below its configured 150 W limit.

GPU0 was not exposed to the runtime. The hosted `llama-server` PID 1164 remained present; its allocation was 14,889 MiB before and after. GPU0 utilization was 0% in both snapshots. Power and temperature moved from 44.46 W / 50 C to 44.94 W / 51 C during the observation window; these are passive samples of the hosted service and are not attributed to the GPU1 workload.

## Identity and limits

- Model: Qwen3-0.6B Q8_0 at the pinned revision and SHA-256 in the manifest; no adapter.
- Runtime binaries: recorded `698fb32` SAFE_CPU and Volta artifacts. The GPU-relevant source is unchanged from that runtime build; the binary hashes match the preceding P5.7b GPU profile.
- The prompt is a controlled retrieval microtask, not a broad external benchmark or user-facing quality evaluation.
- This does not add Qwen4 or Inkling runtime support. Inkling has not been run on GPU0.
- No sustained, dual-GPU or server-batching test was performed. The historical P0.7 power discrepancy remains unresolved.

## Evidence and validation

- [Machine-readable manifest and all raw captures](evidence/2026-12-08-p5-7b-natural-context/)
- [Reproducible T5500 runner](../../scripts/benchmark_p5_7b_natural_context.sh)
- [Evidence regression checks](../../scripts/test_p5_7b_workload_evidence.py)
- Validation: `make test-p5-7b-workload-evidence`, `make docs-check`, `bash -n scripts/benchmark_p5_7b_natural_context.sh`, and `git diff --check`.

P5.7b remains open for broader workload classes, multiple natural-text prompts, broad quality measures, server batching/scheduling and additional latency/cost protocols.
