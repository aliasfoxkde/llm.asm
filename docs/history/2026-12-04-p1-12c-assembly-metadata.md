# P1.12c — Assembly Q4_0 descriptor validation

- **Date:** 2026-12-04
- **Task ID:** P1.12c
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `1e9d8a5`
- **End commit:** `29a514151bf1f09f77f1ad18ac8c8b2bc32c7cd7` (runtime validation and evidence commit)
- **Agent/runtime:** Codex; exact runtime build unknown
- **Skills:** `task-execution`, `hardware-inventory`, and `docs-maintenance` repository skills applied.
- **Tools:** NASM, GNU ld, Make, Python synthetic exporter tests, optimized and SAFE_CPU test executables, no-AVX ISA audit.
- **Scope:** Make assembly v3 validation understand per-tensor Q4_0 payload size/ranges while leaving inference fail-closed until descriptor-driven dispatch is implemented.
- **Implementation:** V3 models defer legacy all-Q8 embedding/layer size assumptions to their explicit descriptors. Metadata validation now checks Q4_0 type/layout, K divisibility, exact `rows * (K/32) * 18` payload length, canonical offsets, non-overlap and file bounds. After successful validation, any Q4_0 tensor receives a distinct unsupported-inference diagnostic before model pointers are constructed or used. v1/v2 validation remains unchanged.
- **Validation:** `make inference` and `make test-inference-safe` passed. Optimized and SAFE_CPU variants of `ASM_BIN=... python3 scripts/test_asmbin_export_metadata.py` passed: v1/v2/v3 Q8 inference, malformed descriptor rejection, valid Q4-only/mixed metadata reaching the explicit Q4 gate. `make test-inference-safe` additionally passed full-binary no-VEX/AVX audit, CPU safe dispatch gate and synthetic one-layer Qwen3 parity (cosine 1.0; max abs `7.6293945e-06`).
- **Evidence:** [optimized/SAFE_CPU metadata tests and hashes](evidence/2026-12-04-p1-12c-assembly-metadata.txt); [P1.12 staged plan](../planning/2026-12-04-p1-12-mixed-q4-integration.md).
- **Limitations:** Q4 tensors are validated but cannot execute in assembly. The explicit gate must remain until P1.12d/e wire embedding, projections, attention Q/K/V, and LM head for both optimized and SAFE_CPU builds. No GPU or performance test was run.
- **Next atomic task:** P1.12d — integrate descriptor-based Q4/Q8 tensor addressing and per-tensor execution dispatch.
