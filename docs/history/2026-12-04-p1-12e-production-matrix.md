# P1.12e — Production mixed v3 Q4_0 and precision reporting

- **Date:** 2026-12-04
- **Task ID:** P1.12e (closes P1.12)
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Agent/runtime:** Codex; exact runtime build unknown
- **Skills:** `task-execution`, `hardware-inventory`, `benchmarking`, and `docs-maintenance` repository skills applied during this task sequence.
- **Tools:** NASM, GCC, Make, production optimized/SAFE_CPU binaries, Python exporter/reference tests, SSH/SCP to actual T5500, no-AVX ISA audit.
- **Scope:** Validate the full v3 tensor-format matrix, expose actual tensor precision at runtime, and enable production mixed Q4_0 inference after all acceptance gates passed.
- **Implementation:** Removed the temporary Q4 inference rejection after descriptor lookup, per-format threadpool dispatch, Q4 row dequantization, projection splitting, embeddings and tied/untied LM heads were wired and tested. Added `--model-info`, which validates a model, prints global v1/v2 precision or every v3 tensor ID/layer/precision, then exits without starting inference. Updated exporter help and CPU support docs. V1/v2 remain legacy global Q8.
- **Validation:** `make test-inference-q4` passed production AVX2 and SAFE_CPU tied/untied, mixed, Q4-only and all-Q4 fixture matrices, malformed descriptor rejection, v1/v2/v3 Q8 regression and precision reporting. The SAFE_CPU binary with identical SHA-256 also passed tied and untied all-Q4 inference on actual T5500 X5675 with cosine 1.0 and max logit errors below `7.7e-6`. No-AVX, kernel/threadpool oracle and documentation checks passed. See [raw matrix evidence](evidence/2026-12-04-p1-12e-production-matrix.txt).
- **Limitations:** Synthetic fixtures validate implementation but do not represent full-model quality or speed. Q4 quality and throughput remain P1.13/P1.14.
- **Next atomic task:** P1.13 — establish Q4 quantization quality gates using representative real model weights and reference outputs.
