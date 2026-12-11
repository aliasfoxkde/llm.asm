# P1.30 — Single-tensor conversion manifest contract

- **Date:** 2026-12-04
- **Task ID:** P1.30
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Skills:** `task-execution`, `docs-maintenance`
- **Scope:** Define and validate an auditable one-tensor GGML Q8_0 to project Q8 split-row conversion record. Synthetic payload only; not a full model converter or runtime path.

## Contract

Added [`scripts/tensor_conversion_manifest.py`](../../scripts/tensor_conversion_manifest.py). Version 1 records source and target format/type/layout, explicit rows/columns convention, source/target byte counts and SHA-256, and the conversion name. Destination runtime tensor ID/layer may be unassigned. The manifest always records `runtime_loadable=false`; a single converted tensor cannot imply that the architecture or model is loadable.

The [synthetic evidence artifact](evidence/2026-12-04-p1-30-single-tensor-conversion.json) contains one 1x32 Q8_0 tensor, its input/output bytes and the validated manifest. It is explicitly fixture-only.

## Validation

- `python3 scripts/test_tensor_conversion_manifest.py` — 4 tests passed: valid source/target hashes and format metadata, source hash mismatch, target format mismatch, shape mismatch, non-loadable invariant, and source payload length rejection.
- `python3 -m py_compile scripts/tensor_conversion_manifest.py scripts/test_tensor_conversion_manifest.py` — passed.
- Manifest helper SHA-256: `17ccf393e1e2622af0f245afb27336a35d99a816c4027d3794504df3629213ca`; tests SHA-256: `756ceba14e12a674c928ba39224a214443aa81fef6b0f86c0950eb00967c6758`; fixture SHA-256: `00b115a952872dfbac75d94cb44db9d1174e484d822c367fab9f34fc08dfd596`.

## Limits and next task

This is a manifest contract around synthetic conversion bytes, not an exporter integration or quality result. Next P1.31 should verify a bounded actual Q8_0 source tensor against the pinned upstream decoder, if the exact model artifact is safely available; otherwise keep it blocked and continue with synthetic paths. Full Inkling export/runtime remains blocked by unsupported tensor decoders, architecture mapping, and loop semantics.
