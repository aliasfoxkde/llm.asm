# P1.12 — Mixed Q4_0/Q8_0 inference integration plan

**Status:** complete. P1.12e enabled production v3 Q4_0 after the descriptor, threadpool, embedding and tied/untied head gates passed. This document's source audit below is the original pre-integration snapshot; for the final production matrix see [P1.12e evidence](../history/2026-12-04-p1-12e-production-matrix.md). Real-model quality/performance are recorded separately under [P1.13](../history/2026-12-04-p1-13-qwen3-quality-report.md) and [P1.14](../history/2026-12-04-p1-14-qwen3-cpu-benchmark.md).
**Parent task:** [P1.12](../tasks/phase-1-cpu-dispatch-quantization.md#checklist).
**Prior validated work:** P1.7–P1.11 establish the pinned Q4_0 block format, Python oracle, v3 descriptors/export, AVX2 matvec, and baseline-safe scalar matvec.

## Source audit findings

- The v3 exporter already emits an explicit descriptor for each tensor: tensor ID/layer, dtype/layout, dimensions, absolute payload offset and byte length. `--q4-tensors` selects eligible matrices independently; norms remain F32.
- Canonical descriptor ordering is fixed: embedding; 11 entries per layer (four F32 norms, then seven projections); final norm; optional untied LM head. This permits direct index computation from `(tensor_id, layer)` after table validation.
- The assembly metadata validator currently accepts only Q8/F32, requires the legacy Q8 byte length, and verifies offsets against an all-Q8 layout. Model initialization then computes projection addresses with Q8 row strides. Fused Q/K/V assumes one common layout.
- SAFE_CPU currently dispatches scalar Q8; optimized CPU dispatches the AVX2 Q8 family. The scalar and AVX2 Q4_0 matvecs are standalone. Embedding dequantization and LM-head precision selection are also Q8-only.
- `scripts/verify_ref.py` decodes v3 descriptors but rejects any Q4_0 tensor before reference weight loading. Existing runtime tests deliberately require Q4_0 files to reject until integration is complete.

## Delivery slices and gates

| ID | Scope | Acceptance evidence |
|---|---|---|
| P1.12a | Prove mixed exporter metadata for several independently selected tensors while retaining F32 norms and Q8 projections | Synthetic exporter test asserts every tensor's precision/layout, exact Q4 row lengths, non-overlap, v1/v2 compatibility, and current runtime's fail-closed behavior. |
| P1.12b | Teach the independent Python model reader to load Q4_0 and mixed Q4/Q8 tensors through descriptor offsets | Tiny deterministic mixed model loads; all tensors map to declared precision; Q4 matvecs and one-token forward logits match a direct dense matrix oracle built from independently dequantized Q4 blocks within declared tolerance. |
| P1.12c | Make assembly metadata validation accept exact Q4_0 lengths/offsets without changing v1/v2 or enabling incomplete dispatch | Malformed descriptor/layout/offset cases reject; Q8 regressions pass; Q4 runtime remains explicitly gated until all execution paths are wired. |
| P1.12d | Resolve model weight pointers and formats from descriptors; add per-call Q8/Q4 dispatch to SAFE_CPU and AVX2 threadpool paths; split fused Q/K/V when formats differ; support Q4 embedding lookup and untied/tied LM-head use | **Implementation complete:** test-only optimized and SAFE_CPU builds pass tied/untied mixed inference; no-AVX audit passes; legacy Q8 v2/v3 outputs match; production gate stays until P1.12e matrix/reporting checks pass. |
| P1.12d1 | Add standalone Q4 threadpool dispatch to the existing balanced row scheduler | AVX2 and SAFE_CPU Q4 threadpool results match the independent dense oracle across one and three threads and partial row ranges; SAFE_CPU executable passes no-AVX audit; existing scalar Q8 threadpool check remains green. |
| P1.12d2 | Resolve per-tensor descriptors into model pointers and split fused projections when formats differ | Synthetic descriptor lookup tests cover all IDs and tied/untied tails; format grouping tests cover equal and mixed Q/K and gate/up precision without enabling incomplete inference. |
| P1.12d3 | Wire descriptor-resolved Q4/Q8 projections, embeddings and tied/untied LM-head execution | Synthetic mixed model inference matches the Python dense oracle on optimized and SAFE_CPU backends, preserving Q8 goldens; Q4 rejection remains until all paths pass. |
| P1.12d3a | Route v3 Q8 norms and projections through descriptors, splitting fused Q/K/V and gate/up calls | v2 and v3 Q8 fixture generation matches byte-for-byte on optimized and SAFE_CPU; Q4 fixtures remain rejected. |
| P1.12d3b | Add descriptor-aware Q4 embedding lookup and tied/untied LM-head projection | Independent row/matvec oracles pass; tied and untied Q4 fixture logits pass optimized and SAFE_CPU checks; production gate remains. |
| P1.12e | Prove representative mixed layouts and precision reporting, then enable v3 Q4 inference | **Complete:** production AVX2 and SAFE_CPU matrix covers tied/untied, mixed/Q4-only/all-Q4 embeddings/projections/heads, F32 norms and malformed files; `--model-info` reports per-tensor precision. Real-model quality/throughput remain separate P1.13/P1.14 gates. |

Do not remove the existing Q4 rejection or advertise Q4 model support before P1.12d/e pass. Never infer tensor precision from the global scale flag when v3 descriptors are available. Preserve v1/v2 readers and Q8 inference behavior. No GPU or hybrid path is in scope.

## Current verified result

P1.12a passes in the synthetic exporter suite: a mixed v3 model carries Q4_0 embedding, q projection, up projection and down projection; remaining projection tensors are Q8; norms remain F32; descriptor ranges do not overlap. The ordinary runtime still rejects Q4_0, as required by the fail-closed gate. P1.12b also passes: the Python model reader loads the mixed file using canonical descriptors, validates every identity/shape/precision/range, compares Q4 matvecs against dense dequantized matrices, and matches one-token forward logits against the direct-matvec oracle. A 128-token real Qwen3 Q8 reference run retained top-1 8835 and matched saved T5500 logits at cosine 1.0 (RMSE 6.91e-6). P1.12c is complete: assembly validates Q4_0 lengths/offsets, rejects malformed metadata, and returns a dedicated unsupported-inference diagnostic for valid Q4 files in optimized and SAFE_CPU builds. The SAFE_CPU no-AVX audit and synthetic inference gate pass.
