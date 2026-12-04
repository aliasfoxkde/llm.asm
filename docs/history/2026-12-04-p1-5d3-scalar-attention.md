# P1.5d3 scalar attention primitives

- **Date/time:** 2026-12-04
- **Task IDs:** P1.5d3
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `ab32cba`
- **End commit:** `fc8640a`
- **Agent/runtime:** Codex; exact runtime build unknown
- **Skills:** `task-execution`, `hardware-inventory`, `docs-maintenance`, and `benchmarking` repository skills read and applied; `.agents/skills/` paths.
- **Tools:** shell (`rg`, `sed`, `make`, Git); repository patch tool.
- **Scope:** Add standalone scalar dot-product and SAXPY primitives for attention score and weighted-value accumulation. Compare to independent C expected values and existing AVX2/FMA implementation.
- **Files/artifacts:** `shared/math_scalar.asm`, `01-qwen3-inference/test_safe_math.c`, `01-qwen3-inference/test_safe_sampler_compare.c`, `Makefile`; [test and audit evidence](evidence/2026-12-04-p1-5d3-scalar-attention.txt).
- **Tests:** `make -B test-safe-math`; `make -B test-safe-q8`; `make docs-check`; `git diff --check` — all passed. The scalar object/test pass no-AVX audits; the AVX comparator runtime-checks AVX2/FMA.
- **Measurements:** Not a benchmark; correctness comparisons only.
- **Decisions:** Tolerances allow expected FMA versus non-FMA rounding: dot absolute error `2e-4`, SAXPY element error `2e-6`.
- **Evidence class:** Test-verified on runtime-observed host `SWARMONE`; host is neither target system.
- **Limitations/blockers:** Primitives are standalone and not wired into transformer. No complete attention/model run and no X5675 validation.
- **Next task:** P1.5d4.
