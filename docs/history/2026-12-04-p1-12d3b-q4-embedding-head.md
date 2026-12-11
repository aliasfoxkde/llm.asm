# P1.12d3b — Q4_0 embedding and LM-head paths

- **Date:** 2026-12-04
- **Task ID:** P1.12d3b (closes the implementation children of P1.12d3 and P1.12d)
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Agent/runtime:** Codex; exact runtime build unknown
- **Skills:** `task-execution`, `hardware-inventory`, and `docs-maintenance` repository skills applied earlier in this task sequence.
- **Tools:** NASM, GCC, Make, AVX2 and SAFE_CPU test binaries, Python exporter/reference/oracle tests, no-AVX ISA audit.
- **Scope:** Add descriptor-driven Q4 row dequantization for embeddings and Q4 tied/untied LM-head matvec; exercise the complete mixed Q4/Q8 forward path in test-only binaries while leaving production fail-closed.
- **Implementation:** Added baseline-safe Q4_0 row dequantization with software FP16 conversion. V3 embedding lookup uses descriptor payload, rows and dtype; v3 LM-head dispatch resolves tied embedding ID 1 or untied ID 14. Added test-only binaries compiled with `ALLOW_Q4_TEST`; production binaries do not define the macro and retain explicit Q4 rejection.
- **Validation:** `make test-inference-q4` exercises tied mixed projections/embedding and untied Q4 embedding/head after a two-token prompt, on optimized and SAFE_CPU. SAFE_CPU logits match the Python reference within `6.7e-6` maximum; AVX2 cosine exceeds `0.9998` and top-1 matches. Q4 dequant/matvec oracle suites, no-AVX audits, existing SAFE_CPU Q8 parity, metadata rejection and docs checks pass. See [raw evidence](evidence/2026-12-04-p1-12d3b-q4-embedding-head.txt).
- **Limitations:** This closes P1.12d dispatch implementation, but not P1.12e production enablement/reporting matrix. Production Q4 inference remains explicitly gated until P1.12e verifies the requested format matrix and precision reporting. No GPU or throughput benchmark was run.
- **Next atomic task:** P1.12e — verify the tied/untied mixed-layout matrix, expose actual per-tensor precision, and only then enable production v3 Q4 inference.
