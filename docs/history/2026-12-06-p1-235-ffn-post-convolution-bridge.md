# P1.235 FFN post-convolution graph bridge

## Scope

Prove that the model-backed weighted MoE result at layer-11 visits 11, 29 and 41 reaches the FFN post-convolution output callback.

## Result

Pinned Inkling2 source calls `build_moe_ffn`, passes its returned tensor directly to `convolve` with `layer.ffn_post_conv`, and names that result `ffn_out`. A CPU callback capture at each visit checks complete GGML source-pointer ancestry from the corresponding `ffn_moe_weighted` tensor to `ffn_out`. The `ffn_out` contract is F32 `[2304,8]` (`SCALE`), and all 18,432 values at each visit are finite. P1.233 normalized-weight and P1.234 expert-weighting arithmetic checks also pass on the same captured trace.

The convolution implementation concatenates the recurrent-history view with current inputs, schedules a recurrent-state store from the convolution window, computes `SSM_CONV`, adds the current input residually, and applies the normalization scale. This task verifies the output bridge, not independent convolution arithmetic or state-write semantics.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-235-validation.json)
- [Compressed raw callback capture](evidence/2026-12-06-p1-235-postconv.tsv.gz)
- [Pinned source/build/run record](evidence/2026-12-06-p1-235-build.txt)
- [Capture source](../../scripts/reference/inkling_ffn_post_conv_capture.cpp)
- [Verifier](../../scripts/verify_inkling_ffn_post_conv_capture.py)
- [Deterministic verifier tests](../../scripts/test_inkling_ffn_post_conv_capture.py)

## Boundary and next work

This is pinned upstream CPU reference graph evidence only. It does not validate the convolution arithmetic independently, recurrent-state slice writes, `llm.asm` inference, generation, model quality, performance, GPU, or hybrid execution. Next atomic task: P1.236 — map the FFN convolution's recurrent-history input and recurrent-state write slice at slots 11/29/41.
