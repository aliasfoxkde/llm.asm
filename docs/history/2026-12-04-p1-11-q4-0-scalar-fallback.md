# P1.11 — Baseline-safe Q4_0 matvec fallback

- **Date:** 2026-12-04
- **Task ID:** P1.11
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `6cb20a9`
- **End commit:** `f16b0e6392c1dc0e5b275917409a628747b370fd` (implementation/evidence commit)
- **Agent/runtime:** Codex; exact runtime build unknown
- **Skills:** `task-execution`, `hardware-inventory`, `benchmarking`, and `docs-maintenance` repository skills applied.
- **Tools:** NASM, GCC, Make, `objdump`-backed ISA audit, Python Q4_0 reference/parity harness, SSH/SCP, taskset, nice, SHA-256.
- **Scope:** Add an isolated baseline-safe scalar Q4_0 × FP32 row-range matvec fallback and compare it against the independent Python quantizer/dequantizer oracle on Fedora i5-13600K and actual T5500 X5675. No model-loader or inference integration.
- **Implementation:** `matmul_q4_0_range_scalar_safe` decodes the pinned 18-byte Q4_0 block format, software-converts the binary16 scale, expands low/high nibbles in reference order, and accumulates row outputs with baseline SSE scalar operations. A compile-time C harness uses x86-64 baseline flags and the same deterministic six-shape/twelve-row-range reference driver as the AVX2 kernel tests.
- **Validation:** `make test-safe-q4-kernel` passed. Both `shared/math_scalar.asm` and `build/test_safe_q4_0` passed `scripts/audit_isa.py --no-avx`. Fedora and T5500 each passed six shapes and twelve row ranges with maximum absolute error `3.3644583e-06`; measured outputs matched the same Python oracle and tolerances. The identical test executable SHA-256 on both hosts is `cc973be84337a2f050b64b57155ce8482f15416fdf2af54d40a28d9c33ba31b8`.
- **Evidence:** [cross-host parity and binary hashes](evidence/2026-12-04-p1-11-q4-0-scalar-parity.txt); `make test-safe-q4-kernel` output recorded in this run; the pinned format and oracle are [P1.7 research](../research/2026-12-04-q4-0-upstream-format.md) and [P1.8 reference](2026-12-04-p1-8-q4-0-reference.md).
- **Documentation/record commit:** `f16b0e6392c1dc0e5b275917409a628747b370fd`.
- **Limitations:** This proves the standalone baseline-safe matvec only. It is not connected to per-tensor metadata selection, model loading, the SAFE_CPU transformer threadpool, or generation. No performance benchmark or quantized-model quality claim was made. P1.12 owns mixed-precision loader/inference integration.
- **Next atomic task:** P1.12 — integrate per-tensor Q4_0/Q8 selection while preserving old formats and SAFE_CPU/optimized behavior.
