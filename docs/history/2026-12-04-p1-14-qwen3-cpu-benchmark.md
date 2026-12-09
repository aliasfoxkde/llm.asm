# P1.14 — Matched Qwen3 Q8 and Q4_0 CPU benchmark

- **Date:** 2026-12-04
- **Task ID:** P1.14 (complete for the P1.13-passing mixed candidate)
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Benchmark source commit:** `b42f275` (randomized paired runner); model/binary artifacts match their recorded hashes.
- **Agent/runtime:** Codex; exact runtime build unknown
- **Skills:** repository `task-execution`, `hardware-inventory`, `benchmarking`, and `docs-maintenance` applied during this task sequence.
- **Tools:** paired CPU runner, taskset, nice, `/usr/bin/time`, SSH/SCP to actual Fedora i5-13600K and T5500 X5675, production AVX2/SAFE_CPU binaries.
- **Scope:** Compare source-matched Q8 v3 and the Q4-embedding/Q8-projection candidate that passed P1.13. The Q4 all-model candidate was excluded because it failed the quality gate.
- **Workload:** Randomized paired run order, fixed 16-token prompt, 16 greedy output tokens, 1/4 threads; Fedora P-core and E-core affinity; T5500 physical-core affinity. Additional 115-token prompt runs cover a longer prefill context. Four repetitions/profile on Fedora P-cores, two on Fedora E-cores and long context, three on T5500 short context; one T5500 long-context pair. Full run manifests preserve individual output hashes, CPU load and timings.
- **Models:** Pinned Qwen/Qwen3-0.6B BF16 revision `c1899de289a04d12100db370d81485cdf75e47ca`. Q8 v3 is 643,481,984 bytes; mixed Q4 embedding/Q8 projections is 565,690,752 bytes (12.1% smaller). Both model and executable SHA-256 values are in the summary and manifests.
- **Results:** T5500 short-context medians were Q8/Q4-mixed 0.79/0.79 tok/s at one thread and 2.92/2.93 at four. Fedora P-core 16-token prompt medians were 20.88/24.90 at one thread and 42.40/45.27 at four, but shared-host spread is material; E-core and longer-context profiles also vary. Across all 23 paired benchmark executions, Q8 and Q4-mixed generated token sequences matched exactly. No stable general Q4 speedup is claimed.
- **Decision:** P1.14 supplies comparable CPU measurements and a 12.1% model-size reduction. The T5500 shows throughput parity within measured spread. Fedora results do not support changing defaults. P1.15 evaluation of Q4_K/Q5/Q6 is deferred: all-Q4 fails quality, and the passing embedding-only candidate does not establish a Pareto case for additional formats.
- **Blockers:** This is Qwen3-only. Inkling weights/runtime, Pi adapter execution and GPU/hybrid evaluation remain outside this result and retain their earlier P0 safety gates.
- **Next atomic work:** P1.16 — document exact ISA/build/model support boundaries and preserve these quality/performance limits in user-facing docs.

## Evidence

- [Summary, exact model/binary hashes and run caveats](evidence/2026-12-04-p1-14-qwen3-cpu-summary.txt)
- [Fedora i5-13600K, P-core, 16-token context](evidence/2026-12-04-p1-14-fedora-physical-16.json)
- [Fedora i5-13600K, P-core, 115-token context](evidence/2026-12-04-p1-14-fedora-context115.json)
- [Fedora i5-13600K, E-core affinity](evidence/2026-12-04-p1-14-fedora-ecores.json)
- [T5500 X5675, physical cores, 16-token context](evidence/2026-12-04-p1-14-t5500-physical-16.json)
- [T5500 X5675, physical cores, 115-token context](evidence/2026-12-04-p1-14-t5500-context115.json)
