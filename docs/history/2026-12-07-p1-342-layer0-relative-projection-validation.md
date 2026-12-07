# P1.342 — Layer-0 relative-position projection and clip validation

The P1.341 trace is checked against payload bytes extracted from the full-file SHA-verified pinned GGUF via `VerifiedTensorPayloads`. The independently evaluated BF16-weight/BF16-rounded-activation dot products cover 384 output rows × 8 tokens and match the upstream raw projection exactly. The source-compatible per-head relative clipping reconstruction covers all 3,072 `Rcur-0` values with maximum absolute error `9.5367431640625e-7` against a `5e-5` tolerance. The projection tolerance is `2e-4`; observed error is zero. The captured projection input matches P1.332's layer-0 Q input bitwise.

- [Validation JSON](evidence/2026-12-07-p1-342-validation.json)
- [Pinned payload manifest](evidence/2026-12-07-p1-342-payload-manifest.json)
- [Payload extractor](../../scripts/extract_inkling_layer0_relative_payloads.py)
- [Projection and clip verifier](../../scripts/verify_inkling_layer0_relative_projection.py)
- [Make targets](../../Makefile)

Payload bytes are kept in ignored `build/` storage; model weights are not committed. The Python code is offline extraction and verification harness only. No runtime assembly operator was added or claimed.

**Boundary:** model-backed CPU reference parity for the isolated projection and clipping boundary. No attention graph integration, full runtime, GPU execution or performance claim. P1.343 is the next task: implement baseline-safe assembly BF16×F32 projection arithmetic against this fixture and an independent C oracle.
