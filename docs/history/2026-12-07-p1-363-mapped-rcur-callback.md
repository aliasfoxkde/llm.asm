# P1.363 — Mapped layer-0 projection and clipping callback

## Result

Added a checked C `inkling_rcur_clip_f32` operator and composed it with P1.361 read-only mapping plus P1.362 generic BF16 projection. It applies learned `[24,16]` per-head scales, accumulates each 16-value row's squared norm in double precision, uses the pinned threshold 8.0 and source-compatible F32 normalization order, and stages all output before writing. The API validates projection, scale, token and output counts, finite inputs/scales/threshold, and preserves output on failure. Aliased input/output is supported.

The composed callback emits all 3,072 `Rcur-0` values for the captured eight-token prompt. Both hosts stay inside the existing `5e-5` callback tolerance:

| Host/source | Projection dispatch max error | Rcur max error | Dispatch result |
|---|---:|---:|---|
| Ryzen 7 5700U, P1.342 payload artifacts rehashed | `1.2398e-5` | `4.7684e-6` | AVX2/NASM used; callback passes |
| T5500 Xeon X5675, full pinned GGUF SHA verified through catalog | `1.9073e-6` | `1.4305e-6` | SSE2 fallback; exact dispatch/SSE2 parity |

## Validation

- `make test-inkling-rcur-clip` — strict C build and synthetic guards, alias, bad counts, NaN threshold, infinity input and failure-atomic checks pass.
- `make test-inkling-bf16-mapped-rcur` — mapped actual payload and callback pass locally.
- The same shared libraries and runner pass on T5500 using the full 11.4 GB GGUF, the verified catalog and same open file descriptor.
- Ruff and `py_compile` pass for the integration runner. P1.362's 13 tensor-view tests continue to pass.
- No GPU compute or graph scheduler was used.

See [combined validation](evidence/2026-12-07-p1-363-validation.json), [local](evidence/2026-12-07-p1-363-local-validation.json), and [T5500](evidence/2026-12-07-p1-363-t5500-validation.json).

**Limit:** this proves a bounded layer-0 callback slice only. It does not connect Q/K/V, convolutions, relative table/sink or attention into a physical-layer graph, and establishes no generation, model throughput or user-facing model support. P1.364 audits the remaining join between validated layer-0 projection/state slices and the attention callback.
