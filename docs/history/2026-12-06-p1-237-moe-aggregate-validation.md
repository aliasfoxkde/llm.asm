# P1.237 ordered MoE aggregation into the convolution input

## Scope

Validate the ordered top-k expert output reduction and prove the resulting tensor matches the FFN post-convolution input for layer-11 core visits 11, 29 and 41.

## Result

The pinned graph applies router weighting to each expert down-projection result, creates per-expert views in ascending expert index, and accumulates them with successive `ggml_add` operations before returning `ffn_moe_out` to the Inkling2 layer builder. A same-run CPU callback capture records both weighted expert outputs and `ffn_moe_out`.

All 18,432 aggregate values at each visit match an independent sequential F32 reduction bitwise. Each aggregate also matches the `current_hex` input from the matching P1.202 layer-11 FFN convolution capture bitwise. Those three P1.202 files are SHA-256 pinned by the verifier. The combined capture also preserves the P1.233 normalization/P1.234 weighting checks and captures finite `ffn_out` values.

The captured `MUL_MAT_ID` tensor has GGML dimensions `[embedding, expert, token]`; its flat storage is interpreted as `[token, expert, embedding]` for reduction. A first verifier draft used expert-major interpretation and failed all values. The corrected layout matches `ggml_view_2d`'s expert stride and the model-backed aggregate.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-237-validation.json)
- [Compressed raw callback capture](evidence/2026-12-06-p1-237-aggregate.tsv.gz)
- [Pinned source/build/run record](evidence/2026-12-06-p1-237-build.txt)
- [Capture source](../../scripts/reference/inkling_ffn_moe_aggregate_capture.cpp)
- [Verifier](../../scripts/verify_inkling_ffn_moe_aggregate_capture.py)
- [Deterministic tests](../../scripts/test_inkling_ffn_moe_aggregate_capture.py)
- [P1.202 slot 11/29/41 convolution traces](evidence/2026-12-05-p1-202-layer11-ffn-pass0.tsv.gz), [pass 1](evidence/2026-12-05-p1-202-layer11-ffn-pass1.tsv.gz), [pass 2](evidence/2026-12-05-p1-202-layer11-ffn-pass2.tsv.gz)

## Boundary and next work

This validates the upstream CPU reference aggregate and the cross-run convolution-input bridge for the fixed prompt. It does not run the complete `llm.asm` graph/runtime or establish generation, quality, performance, GPU or hybrid support. Next: P1.238 — validate the static FFN short-convolution equation from this input and the model-backed history/filter captures.
