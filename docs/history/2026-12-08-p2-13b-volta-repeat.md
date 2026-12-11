# P2.13b — Five-run UUID-pinned Volta model repeat

**Date:** 2026-12-08 UTC  
**Status:** five bounded requests completed with deterministic output; throughput baseline remains open  
**Task:** P2.13 regression follow-up on the explicit GPU1 UUID route.

Five separate Qwen3-0.6B Q8_0 inference requests ran under the exclusive T5500 GPU lock, filtered to GPU1 UUID `GPU-027a17b6-6c89-5218-6011-b90f4980362d`, with one host inference thread, context 256, the same 22 prompt token IDs, greedy sampling, and eight generated tokens. All five completed and produced token IDs `70293,14324,7269,6172,65192,44378,553,3070`. No failed request or token mismatch occurred.

| Metric | Observed range | Median |
|---|---:|---:|
| Prefill, 22 tokens | 521.56–569.78 tok/s | 568.99 tok/s |
| Decode, 8 tokens | 466.68–484.40 tok/s | 483.60 tok/s |

These are retained as diagnostic samples only. The CPU-only Qwen4 pilot remained active and occupied CPUs 0–5; the inference thread was pinned to CPU6, an SMT sibling of a pilot CPU. The CPU contention and short fixed workload invalidate these measurements as a quiet-host baseline. The output repeat confirms route-level determinism for this one model and prompt, not a broad reliability or quality suite.

GPU0 remained at 14,855 MiB and 0% utilization. After ten seconds of cooldown, GPU1 was at 0 MiB, 0%, 42°C, and 25.92 W under the unchanged 150 W configured cap. No sustained or dual-GPU load ran.

Full per-run output and metadata: [evidence directory](evidence/2026-12-08-p2-13b-volta-repeat/). The [P2.9 report](2026-12-08-p2-9-volta-model.md) remains the provisional multi-run throughput reference pending a quiet-host repetition; P2.13 remains partial.
