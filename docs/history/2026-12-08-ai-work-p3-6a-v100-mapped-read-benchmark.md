# AI-assisted work record — P3.6a V100 mapped-read microbenchmark

- **Date:** 2026-12-08 UTC
- **Task IDs:** P3.6a complete; P3.6 partial, P3.6b open.
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`.
- **Start commit:** `c187647`.
- **End commit:** `a5cfa18` (`feat(memory): benchmark mapped V100 row reads`). This work record is committed in the follow-up history-reference commit.
- **Agent/runtime:** Codex, model/runtime version unknown.
- **Skills:** `task-execution`, `docs-maintenance`, `hardware-inventory`, and `benchmarking` were read/applied in the active work chain from `.agents/skills/`.
- **Tools:** shell commands, Make, SSH to `192.168.0.203`, CUDA Driver API test binary, `ptxas`, Git, and the configured documentation checks. Primary NVIDIA CUDA Driver API and Programming Guide pages are linked from the research note.
- **Scope:** bounded synthetic comparison of mapped V100 host reads and CPU gather plus pinned H2D; tighten pin-state lifecycle semantics; retain reproducible measurements and limitations.
- **Implementation:** added `memory_region_set_pin_state` and require unpinned host memory before finalizing a retired region; added three deterministic mapped-read patterns, parity checking, warm-up and raw sample output to the test-only CUDA executable; added a UUID-pinned locked Make target.
- **Tests:** `make test-memory-region test-readonly-file-region test-pinned-staging-pool test-qwen4-ple build/test_pinned_staging_cuda docs-check` passed. ASan/UBSan builds of memory-region, read-only-file-region and staging-pool tests passed. No-AVX audits passed. `git diff --check` passed. The locked remote benchmark passed all three parity cases.
- **Measurements:** see [report](2026-12-08-p3-6a-v100-mapped-read-benchmark.md), [transcript](evidence/2026-12-08-p3-6a-v100-mapped-read-benchmark/validation.txt), and [manifest](evidence/2026-12-08-p3-6a-v100-mapped-read-benchmark/manifest.json).
- **Evidence class:** test-verified, runtime-observed, and measured for a single exploratory session; not a quiet-host baseline.
- **Limitations/blockers:** CPU pilot PID 442520 shared physical cores 0–5 with sibling cores; synthetic 8 MiB table only; no model trace, inference integration, RTX run, repeated quiet-host series or cache policy decision. P0.7 and P0.10 gates remain in force.
- **Next task:** P3.6b quiet-host/model-derived repeat when the CPU pilot releases the cores; RTX part after P0.10. P3.7 remains downstream of the access-policy evidence.
