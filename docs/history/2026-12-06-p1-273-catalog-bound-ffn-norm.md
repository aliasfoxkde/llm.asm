# P1.273 catalog-bound FFN norm vector

## Result

The later-pass controller/RMS/FFN harness now reads `blk.11.ffn_norm.weight` through `InklingTensorCatalog` and `VerifiedTensorPayloads` rather than using the P1.226 captured vector as the C norm-weight operand. The catalog descriptor is F32/raw type 0, rank 1, GGUF shape `(2304,)`, absolute offset `6,005,434,496`, and payload length 9,216 bytes. Its raw payload SHA256 is `bb18fbd69faaee925440f1fbc2652edcf7ab791b2dbe89fa83ec3ceffe5a0794`.

The loaded vector matches P1.226's captured norm weight bytewise at slots 29 and 41. The C-weighted results continue to match P1.226 outputs exactly and are passed into the validated projection branch. All 192 routes, 55,296 inputs, convolution references, captured outputs and recurrent-state gates pass.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-273-validation.json)
- [Build record](evidence/2026-12-06-p1-273-build.txt)
- [Quality log](evidence/2026-12-06-p1-273-quality.txt)
- [Composition harness](../../scripts/verify_inkling_control_norm_ffn_branch.py)
- [Catalog-bound source](../../scripts/inkling_tensor_views.py)

## Scope boundary

This replaces one model parameter source. Loop-control operands, router IDs/weights, convolution references, and state remain capture-driven; this does not make a full loader/runtime or complete layer graph.
