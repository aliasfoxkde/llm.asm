# P1.164 actual Q5_K output-row projection oracle

- **Date:** 2026-12-05
- **Source identity:** pinned IQ3_S GGUF, 11,425,259,648 bytes; streamed SHA256 verification matched `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb` before the row read.
- **Tensor/layout:** `output.weight`, GGML Q5_K, GGUF shape `[2304, 201024]`; row 0 is 2,304 contiguous values represented by nine 176-byte blocks. The verifier enforces the pinned catalog and row bounds.
- **Actual payload read:** 1,584 bytes at tensor-relative offset 0. The whole 318,422,016-byte tensor was not materialized.
- **Projection:** deterministic synthetic FP32 activation `((i*37+11)%257-128)/128`; ordered scalar dot computed from Python-decoded Q5_K values and by an independent compiled C Q5_K decoder/dot oracle. Both matched bitwise at `0x3f24fc1e`.
- **Evidence:** [machine-readable result](evidence/2026-12-05-p1-164-output-row-projection.json), [validation transcript](evidence/2026-12-05-p1-164-validation.txt), [Python verifier](../../scripts/verify_inkling_q5_k_projection_row.py), [C oracle](../../scripts/reference/q5_k_projection_oracle.c).
- **Validation:** full model SHA verified by the bounded reader; verifier compiled and ran the C oracle; 18 focused projection, attention/residual, loop and controller tests pass; `make docs-check` and `git diff --check` pass.
- **Boundary:** this is a single real stored row with a synthetic activation. It is not a model-derived projection, matrix multiply, graph path, inference, quality check, or benchmark. Stage D remains gated on real multidimensional projections and graph/state integration.
- **Next:** inspect whether the source runtime exposes a deterministic projection input tensor that can be validated without implementing a speculative graph; if not, keep Stage D blocked and prioritize externally blocked hardware prerequisites.
