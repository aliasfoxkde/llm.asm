# P1.174 — Validate all captured Q5_K graph projections

**Date:** 2026-12-05  
**Status:** Complete for all Q5_K matrix multiplies observed in the fixed prompt's upstream graph execution.

## Scope

Extended the pinned llama.cpp evaluation callback to capture every `MUL_MAT` whose weight input has raw GGML type Q5_K. The callback preserves graph order and each repeated tensor occurrence, including repeated physical-layer weights in Inkling2Loop passes. It captures the last prompt token's immediate FP32 input and evaluated output for each operation.

The verifier requires exact coverage of all Q5_K rank-2 tensor names in the pinned 704-tensor catalog. For every captured use, it validates dimensions and finite input/output values, uses the assembly Q8_K quantizer, streams the verified Q5_K tensor rows in 1,024-row chunks through the typed C API, and compares assembly, C oracle, and upstream outputs.

## Verification

- The pinned CPU llama.cpp graph produced **45 Q5_K projection uses across all 29/29 Q5_K rank-2 tensors** in the source inventory.
- Repeated loop weights were observed three times in graph order; all other observed projections occurred once. The fixed prompt was `What is 1 + 1?`; each trace records its captured token count and values.
- All model and tensor ranges were verified through the pinned source hash and tensor-view catalog. Q8_K blocks from the assembly quantizer matched Python byte-for-byte.
- All assembly results matched the independent C oracle exactly. The maximum absolute error against upstream across every projection was `5.340576e-5` (limit `0.005`).
- Maximum Q5_K payload chunk was 2,162,688 bytes; tensor rows were streamed, not decoded/materialized in full.
- Four trace parser tests passed. No performance or full Inkling runtime claim is made.

## Evidence

- [Raw all-projection trace](evidence/2026-12-05-p1-174-upstream-all-q5-projections.tsv)
- [Machine-readable per-use validation](evidence/2026-12-05-p1-174-all-q5-projections.json)
- [Validation output](evidence/2026-12-05-p1-174-all-q5-projections-validation.txt)
- [Upstream runtime log](evidence/2026-12-05-p1-174-upstream-q5-matrices-runtime.txt)
- [Pinned build/run provenance](evidence/2026-12-05-p1-174-capture-build.txt)
- [Callback capture fixture](../../scripts/reference/inkling_q5_projection_trace.cpp)
- [Projection verifier](../../scripts/test_inkling_all_q5_projections.py) · [Parser tests](../../scripts/test_inkling_all_q5_projections_unit.py)

## Boundary and next task

This verifies real Q5_K matrix operations from one upstream prompt. It does not implement GGUF loading, graph scheduling, recurrent state, attention/convolution/residual/controller/MoE execution, other quantized formats, adapter application, token generation, or target performance. Next, instrument the pinned upstream graph's matrix operations across all source tensor types and map each use to an existing `llm.asm` runtime implementation or a missing operator/decoder, then select the next source-supported implementation task.
