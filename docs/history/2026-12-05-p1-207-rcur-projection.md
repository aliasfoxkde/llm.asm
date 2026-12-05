# P1.207 — Validate BF16 relative-position projection and clipping

- **Status:** complete for the bounded layer-11 R projection slice.
- **Date:** 2026-12-05.
- **Source:** pinned llama.cpp `171527522610996f5f0acf12334e185156ca8f44`.
- **Model:** `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, SHA256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- **Execution:** CPU only, one thread, `n_gpu_layers=0`, fixed eight-token prompt `What is 1 + 1?`.

## Method and result

Captured the raw BF16 `MUL_MAT` for `blk.11.attn_rel.weight` at occurrences 0/1/2 and paired them with the P1.206 callbacks `Rcur-11`, `Rcur-29`, and `Rcur-41` at visit slots 11/29/41. The model tensor and clip scale payloads are read only after verifying the complete source model hash.

The independent projection reference widens the stored BF16 matrix values and applies the pinned GGML dot input contract. Because `GGML_TYPE_BF16` declares BF16 as its `vec_dot_type`, F32 activations are rounded to BF16 with the source's round-to-nearest-even rule before the dot product. The reference then accumulates products in F64 and rounds the result to F32. The source contract is in pinned `ggml-cpu.c` type traits and `ggml-impl.h` conversion code; `ggml_vec_dot_bf16` is in `ggml-cpu/vec.cpp`.

The final-token raw projection and source clip results match across all visits:

| Visit slot | Raw projection max error | Post-clip max error |
|---:|---:|---:|
| 11 | `5.960464e-7` | `1.430511e-6` |
| 29 | `7.152557e-7` | `9.536743e-7` |
| 41 | `4.768372e-7` | `9.536743e-7` |

Projection tolerance is `2e-4`; clip tolerance is `5e-5`. All captured tau values are exactly 1 for prompt positions 0–7, and each callback output exactly equals the clipped tensor multiplied by tau. This fixture validates the identity tau case, not non-identity log scaling.

## Evidence and validation

- [Three-visit validation JSON](evidence/2026-12-05-p1-207-rcur-validation.json)
- [Pass 0 projection capture](evidence/2026-12-05-p1-207-rproj-pass0.tsv.gz), [pass 1](evidence/2026-12-05-p1-207-rproj-pass1.tsv.gz), [pass 2](evidence/2026-12-05-p1-207-rproj-pass2.tsv.gz)
- [Capture build](evidence/2026-12-05-p1-207-projection-capture-build.txt) and per-visit [pass 0](evidence/2026-12-05-p1-207-rproj-pass0-capture.txt.gz), [pass 1](evidence/2026-12-05-p1-207-rproj-pass1-capture.txt.gz), [pass 2](evidence/2026-12-05-p1-207-rproj-pass2-capture.txt.gz) logs.
- [Focused tests](evidence/2026-12-05-p1-207-tests.txt): `python3 scripts/test_verify_inkling_rcur_projection.py` — 3 passed.
- [Documentation checks](evidence/2026-12-05-p1-207-docs-check.txt): `make docs-check` — passed.
- `python3 -m py_compile scripts/verify_inkling_rcur_projection.py scripts/test_verify_inkling_rcur_projection.py` — passed.

## Boundary

This validates BF16 projection, per-channel scale, rowwise relative clipping, and identity tau only. It does not validate relative-bias table construction, sink subtraction/normalization, softmax, QK attention, K clipping, QKV gating, full graph execution, model runtime, adapters, quality, or performance. GPU, Volta, and hybrid-scheduling gates remain closed.

**Next atomic work:** P1.208 — audit capture feasibility for the layer-11 relative-bias table and attention sink path, including their exact model tensors, source equations, graph nodes, and prerequisites for a bounded model-backed comparison.
