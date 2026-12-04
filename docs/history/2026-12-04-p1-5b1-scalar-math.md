# P1.5b1 — Baseline-safe scalar math slice

- **Date/time:** 2026-12-04 (UTC time not captured)
- **Task IDs:** P1.5b1 (partial progress within P1.5b and P1.5)
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `babaa01368a88ab4a9d05f186d7f98cd2588ae07`
- **End commit:** `67ad1483ecda4e7999f34c5f0975d7a54e4bccfc`
- **Agent/runtime:** Codex; execution host `SWARMONE`, Debian 13 x86_64, AMD Ryzen 7 5700U
- **Skills:** `task-execution`, `hardware-inventory`, `benchmarking`, `docs-maintenance`; repository skill instructions are under `.agents/skills/`.
- **Tools:** NASM; GNU C compiler; GNU `objdump`; Python 3; `make test-safe-math`.
- **Scope:** Add baseline-safe scalar math routines needed by the future fallback without changing current inference dispatch.
- **Files/artifacts:** `shared/math_scalar.asm`, `01-qwen3-inference/test_safe_math.c`, `scripts/audit_isa.py`, `Makefile`, and [safe math output](evidence/2026-12-04-p1-5b1-scalar-math.txt). The docs checker was extended to recognize numbered subtask IDs; its six-fixture result is [recorded here](evidence/2026-12-04-p1-5b1-docs-check.txt). The existing backend regression is [recorded here](evidence/2026-12-04-p1-5b1-avx2-regression.txt).
- **Tests:** `make test-safe-math` passed. The harness checked 19 exp edge inputs, infinity/NaN behavior, 100,000 deterministic exp inputs, RoPE, RMSNorm, softmax, SiLU and vector add. `objdump` found no VEX/AVX mnemonics in either the math object or C test executable. The harness was compiled with `-march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c -fno-tree-vectorize`. `make docs-check` passed all six fixtures and repository checks. `make test-math && python3 scripts/test_math.py build/test_math` passed the existing AVX2/FMA/F16C math and Q8 regression.
- **Measurements:** No performance benchmark; correctness and ISA evidence only.
- **Decisions:** Keep these routines as explicit `_safe` symbols until math coverage and the whole inference backend are complete. Do not select or execute them as a full backend yet.
- **Evidence class:** Test-verified on the Ryzen execution host; ISA scan limited to the two audited artifacts.
- **Limitations/blockers:** Scalar sin/cos, log/exp, RoPE-frequency setup, argmax and sampling remain unimplemented. These routines are not integrated into model inference. No X5675 execution or target benchmark was run.
- **Next task:** P1.5b2 — add baseline-safe sin/cos, log/exp and RoPE-frequency helpers, with parity tests.
