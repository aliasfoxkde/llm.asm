# P1.12d2 — Descriptor lookup and format grouping

- **Date:** 2026-12-04
- **Task ID:** P1.12d2 (child of open P1.12d)
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Agent/runtime:** Codex; exact runtime build unknown
- **Skills:** `task-execution`, `hardware-inventory`, and `docs-maintenance` repository skills applied earlier in this task sequence.
- **Tools:** NASM, GCC, Make, optimized and SAFE_CPU inference builds, synthetic descriptor test, exporter metadata tests, no-AVX audit.
- **Scope:** Resolve canonical v3 descriptor identities and determine whether two tensors share dtype/layout, while preserving the Q4 inference gate.
- **Implementation:** Added `tensor_metadata_find` and `tensor_metadata_same_format` in a baseline-safe shared assembly module. `model_init` stores the validated v3 ATMD table pointer in the context and clears it for v1/v2. The synthetic harness covers IDs 1–14 over 1/3/28 layers, tied/untied tails, invalid identities and layers, equal format pairs, and mixed Q4/Q8 projection pairs.
- **Validation:** `make inference inference-safe test-tensor-metadata`, `make test-inference-safe`, and optimized plus SAFE_CPU `scripts/test_asmbin_export_metadata.py` passed. Q4 and mixed Q4/Q8 inference continue to fail closed. See [raw evidence](evidence/2026-12-04-p1-12d2-descriptor-lookup.txt).
- **Limitations:** The transformer still uses legacy fixed-stride pointers for inference. Projection calls are not yet descriptor-driven; embeddings and LM heads are not wired for Q4. No performance benchmark or GPU test was run.
- **Next atomic task:** P1.12d3 — wire descriptor-resolved mixed Q4/Q8 execution through projections, embeddings and LM head.
