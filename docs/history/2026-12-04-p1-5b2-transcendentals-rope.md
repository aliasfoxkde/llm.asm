# P1.5b2 — Baseline-safe transcendental and RoPE helpers

- **Date/time:** 2026-12-04 (UTC time not captured)
- **Task IDs:** P1.5b2 (partial progress within P1.5b and P1.5)
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `07c3a21c29d08bf250906329a602a8bfcfd72dac`
- **End commit:** `ac6005fd7157c08a4baab041c0171150d6084c4f`
- **Agent/runtime:** Codex; execution host `SWARMONE`, Debian 13 x86_64, AMD Ryzen 7 5700U
- **Skills:** `task-execution`, `hardware-inventory`, `benchmarking`, `docs-maintenance`; repository skill instructions are under `.agents/skills/`.
- **Tools:** NASM, GNU C compiler, GNU `objdump`, Python 3 and `make`.
- **Scope:** Add baseline-safe scalar sin/cos, log/exp, RoPE frequency initialization, YaRN adjustment and RoPE table generation as separate symbols. Keep current AVX2 dispatch and inference path unchanged.
- **Files/artifacts:** `shared/math_scalar.asm`, `01-qwen3-inference/test_safe_math.c`, `01-qwen3-inference/test_safe_math_shim.asm`, and [safe math output](evidence/2026-12-04-p1-5b2-transcendentals-rope.txt). Existing-path regression: [AVX2 math/Q8](evidence/2026-12-04-p1-5b2-avx2-regression.txt). Documentation validation: [six fixture checks](evidence/2026-12-04-p1-5b2-docs-check.txt).
- **Tests:** `make -B test-safe-math` passed from forced rebuild, including scalar edge cases, 100,000 deterministic double exp inputs, sin/cos through ±1e7, log over 1e-300..1e300, RoPE frequencies, YaRN correction, and scaled RoPE tables. `objdump` found no VEX/AVX mnemonics in the scalar object or test executable. Existing `make test-math && python3 scripts/test_math.py build/test_math` passed. `make docs-check` passed.
- **Measurements:** No performance benchmark; correctness and ISA evidence only.
- **Decisions:** Keep the implementation standalone until P1.5b3 math selection helpers and remaining fallback kernels are complete. Do not enable the path as a full inference backend.
- **Evidence class:** Test-verified on the Ryzen execution host; ISA scan limited to tested artifacts.
- **Limitations/blockers:** These routines are not connected to `math.asm` call sites or model inference. No X5675 execution or target benchmark was run.
- **Next task:** P1.5b3 — deterministic scalar argmax and sampling helpers.
