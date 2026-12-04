# P1.5e1 separate SAFE_CPU dispatch and startup gate

- **Date/time:** 2026-12-04
- **Task IDs:** P1.5e1; P1.6 dispatch test progress
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `58c94fa`
- **End commit:** `986f013` (P1.5e1 implementation)
- **Agent/runtime:** Codex; exact runtime build unknown
- **Skills:** `task-execution`, `hardware-inventory`, `docs-maintenance`, and `benchmarking` repository skills applied; `.agents/skills/` paths.
- **Tools:** shell (`make`, `python3`, Git); repository patch tool.
- **Scope:** Add a SAFE_CPU-specific CPU feature decoder/startup action that selects the scalar Q8 backend for X5675-class and AVX2-class CPUs while preserving the optimized executable's existing dispatch.
- **Files/artifacts:** `shared/cpu_features.asm`, `shared/cpu_features.inc`, `shared/threads.asm`, `01-qwen3-inference/test_cpu_safe_gate.asm`, `Makefile`; [dispatch and binary evidence](evidence/2026-12-04-p1-5e1-safe-dispatch.txt).
- **Tests:** `make -B test-inference-safe`; `make -B inference`; `make test-cpu-gate`; `make docs-check`; `git diff --check` — all passed.
- **Measurements:** Not a benchmark. Synthetic forward parity and mocked CPUID/startup decisions only.
- **Decisions:** Keep normal optimized dispatch unchanged. SAFE_CPU has its own feature object and can select scalar execution; this makes the safe binary ready for target validation but does not constitute target support acceptance.
- **Evidence class:** Test-verified on runtime-observed host `SWARMONE`; X5675 behavior is mocked, not runtime-observed.
- **Limitations/blockers:** No target host available, no real X5675 inference or baseline. Production model quality/performance remain unmeasured.
- **Next task:** P1.5e2.
