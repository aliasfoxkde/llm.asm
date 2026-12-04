# P1.5d4a scalar Q8 threadpool integration

- **Date/time:** 2026-12-04
- **Task IDs:** P1.5d4a
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `9effb1b`
- **End commit:** `50074e8`
- **Agent/runtime:** Codex; exact runtime build unknown
- **Skills:** `task-execution`, `hardware-inventory`, `docs-maintenance`, and `benchmarking` repository skills read/applied; `.agents/skills/` paths.
- **Tools:** shell (`make`, `rg`, `objdump`, `gdb`, Git); repository patch tool.
- **Scope:** Add an explicit safe Q8×FP32 threadpool entry that routes main and worker row ranges to the standalone scalar kernel and skips Q8 activation quantization.
- **Files/artifacts:** `shared/threads.asm`, `Makefile`, `01-qwen3-inference/test_safe_tp_q8.c`; [test/audit evidence](evidence/2026-12-04-p1-5d4a-scalar-threadpool.txt).
- **Tests:** `make -B test-safe-tp-q8`; `make -B inference`; `make -B test-safe-math test-safe-q8`; `make test-cpu-gate`; `git diff --check` — all passed.
- **Measurements:** Not a benchmark; correctness checks only.
- **Decisions:** Keep scalar threadpool dispatch explicit and opt-in. Do not change CPU feature selection because transformer math/attention still contain direct AVX2 dependencies.
- **Evidence class:** Test-verified on runtime-observed host `SWARMONE`; host is neither target system.
- **Limitations/blockers:** No transformer call sites use this API; no end-to-end model inference or X5675 validation. Existing dispatch remains AVX2-Q8 or unsupported.
- **Next task:** P1.5d4b.
