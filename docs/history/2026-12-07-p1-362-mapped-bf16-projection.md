# P1.362 — Mapped BF16 projection through generic dispatch

## Result

Connected the P1.341 layer-0 BF16 projection input and upstream output to the C read-only mapper from P1.361, then invoked the generic variable-token API over the mapped rows. The exact tensor is `blk.0.attn_rel.weight`, GGML BF16 type 30, shape `[2304,384]`, 1,769,472 bytes. Eight captured token activations produce 3,072 values. Both generic dispatch and explicit SSE2 are checked against the pinned upstream capture at `2e-4` tolerance.

| Host/source | Generic dispatch max error | Explicit SSE2 max error | Dispatch |
|---|---:|---:|---|
| Ryzen 7 5700U, SHA-verified P1.342 payload artifact | `1.2398e-5` | `1.9074e-6` | AVX2 NASM available; paths differ within tolerance |
| T5500 Xeon X5675, complete pinned GGUF through `VerifiedTensorPayloads` and same open fd | `1.9074e-6` | `1.9074e-6` | AVX2 unavailable; exact SSE2 fallback parity |

On T5500 the Python catalog validates the pinned source manifest, full model SHA-256, tensor inventory, sidecar and role map. `VerifiedTensorPayloads` verifies the complete 11,425,259,648-byte model on the descriptor used by the C mapper, and descriptor identity/mtime remain stable across projection. On the local host, the previously extracted P1.342 tensor artifact was independently rehashed against the pinned tensor-payload digest; the full GGUF was not present locally.

## Validation

- `make test-inkling-bf16-mapped-projection` — pass on Ryzen using the verified P1.342 payload artifact.
- `python3 -m py_compile ...` and Ruff on the runner, catalog reader and tests — pass.
- `PYTHONPATH=scripts python3 scripts/test_inkling_tensor_views.py` — 13 tests pass, including verified-fd access and mutation rejection.
- The same mapped-projection runner passed on T5500 with the full pinned GGUF; remote evidence was copied back from the host.
- No GPU compute; no end-to-end graph callback or inference was exercised.

Machine-readable per-host and combined evidence: [combined validation](evidence/2026-12-07-p1-362-validation.json), [local](evidence/2026-12-07-p1-362-local-validation.json), and [T5500](evidence/2026-12-07-p1-362-t5500-validation.json).

**Limit:** one projection operator only. The loader-to-view-to-kernel path is now exercised, but model graph dispatch, post-projection clipping, full generation and model throughput remain unvalidated. P1.363 composes clipping into the same bounded callback fixture.
