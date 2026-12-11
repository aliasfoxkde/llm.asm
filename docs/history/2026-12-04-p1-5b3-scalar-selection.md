# P1.5b3 — Baseline-safe argmax and top-p sampling

- **Date/time:** 2026-12-04 (UTC time not captured)
- **Task IDs:** P1.5b3; completes P1.5b (P1.5 remains blocked)
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `607781b09a1345961809743af5f4f3e4d737bb09`
- **End commit:** `8bd63b91565e077043a2fb0bdbae6b0bff8a91af`
- **Agent/runtime:** Codex; execution host `SWARMONE`, Debian 13 x86_64, AMD Ryzen 7 5700U
- **Skills:** `task-execution`, `hardware-inventory`, `benchmarking`, `docs-maintenance`; repository instructions were read from `.agents/skills/`.
- **Tools:** NASM, GNU C compiler, GNU `objdump`, GNU gdb for failure diagnosis, Python 3 and `make`.
- **Scope:** Add standalone scalar argmax and xorshift64* top-p sampling helpers and compare behavior to the current AVX2 implementation.
- **Files/artifacts:** `shared/math_scalar.asm`, `01-qwen3-inference/test_safe_math.c`, `01-qwen3-inference/test_safe_sampler_compare.c`, `Makefile`, and [comparison output](evidence/2026-12-04-p1-5b3-scalar-selection.txt).
- **Tests:** `make test-safe-math` passed. The scalar object and safe-only test binary contain no VEX/AVX mnemonics. Safe argmax and sampling matched the AVX2 reference over 128 deterministic cases spanning vocabularies 1–512, four temperatures, five top-p settings, and tie cases; sampled token IDs, updated RNG state and probabilities matched. The scalar math/trig/RoPE suite also passed. `make docs-check` passed.
- **Measurements:** No performance benchmark; correctness and ISA evidence only.
- **Decisions:** P1.5b is complete as a standalone primitive set. Do not enable it for model inference until Q8 matmul, transformer integration and whole-binary dispatch/ISA gates pass.
- **Evidence class:** Test-verified on the Ryzen execution host; AVX2 comparison is an oracle comparison on this AVX-capable host.
- **Limitations/blockers:** Neither fallback integration nor X5675 execution was performed. The X5675 remains untouched. An initial safe-math run exposed a general-protection fault from an unaligned 128-bit sign-mask constant; the constant was aligned and the full test suite then passed.
- **Next task:** P1.5c — baseline-safe Q8 matmul and software FP16 scale decoding.
