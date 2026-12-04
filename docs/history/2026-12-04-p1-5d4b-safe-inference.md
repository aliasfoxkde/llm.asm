# P1.5d4b/c compile-time safe CPU inference path

- **Date/time:** 2026-12-04
- **Task IDs:** P1.5d4b, P1.5d4c; completes P1.5d4 and P1.5d implementation slices
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `cca4493`
- **End commit:** `f26df70`
- **Agent/runtime:** Codex; exact runtime build unknown
- **Skills:** `task-execution`, `hardware-inventory`, `docs-maintenance`, and `benchmarking` repository skills read and applied; `.agents/skills/` paths.
- **Tools:** shell (`make`, `python3`, `objdump`, `rg`, `git`); repository patch tool.
- **Scope:** Wire scalar math, attention, selection, Q8 projections and serving into an isolated compile-time SAFE_CPU inference binary while leaving the normal optimized build and X5675 startup gate unchanged.
- **Files/artifacts:** `shared/transformer.asm`, `shared/threads.asm`, `01-qwen3-inference/main.asm`, `01-qwen3-inference/serve.asm`, `Makefile`, `scripts/test_safe_inference.py`; [build/audit/parity evidence](evidence/2026-12-04-p1-5d4b-safe-inference.txt).
- **Tests:** `make -B test-inference-safe`; `make -B inference`; `make test-math && python3 scripts/test_math.py build/test_math`; `make test-cpu-gate`; `make -B test-safe-math test-safe-q8 test-safe-tp-q8`; `make docs-check`; `git diff --check` — all passed.
- **Measurements:** Not a benchmark. Synthetic forward parity: cosine `1.000000000`, max absolute logit difference `7.6293945e-06`, top-1 match; one layer, four threads, Q8_0, FP16 scales, QK norm, YaRN.
- **Decisions:** Compile-time `SAFE_CPU=1` excludes optimized math/matmul objects and chooses scalar functions at assembly time. The standard binary's CPU dispatch remains unchanged. No X5675 use is permitted until P1.5e and target validation pass.
- **Evidence class:** Test-verified on runtime-observed `SWARMONE`; target-specific behavior remains unverified.
- **Limitations/blockers:** Synthetic one-layer model, not full Qwen3-0.6B or target model. No production tokenizer or target baseline. Startup dispatch still rejects X5675 despite the safe binary's no-AVX proof.
- **Next task:** P1.5e.
