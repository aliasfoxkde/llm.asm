# P1.263 later-pass state-mix capture

## Result

Extended the pinned llama.cpp CPU capture to retain the state stack, query, softmax probabilities, weighted mix, and control intermediates for layer-11 state slots 29 and 41. The capture checks graph ancestry and the score/softmax storage alias, and snapshots reusable graph buffers at evaluation time.

An independent NumPy F64 calculation validates 48 probabilities and 36,864 mix outputs. Maximum probability errors are `9.51e-8` at slot 29 and `8.17e-8` at slot 41. Maximum weighted-mix errors are `2.58e-6` and `3.42e-6`, below the `2e-6` probability and `2e-4` mix limits. At both visits, the captured mix output matches `mixed_cur` bytewise in the same run and the P1.223 control trace bytewise.

The initial experiment exposed buffer reuse: reading the softmax at the later norm callback returned overwritten temporary contents. The final capture snapshots candidate state-stack, softmax, and output tensors during their own evaluation callbacks, then validates the saved values against the final control callback. No numerical values are guessed or synthesized.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-263-validation.json)
- [Compressed upstream capture](evidence/2026-12-06-p1-263-multivisit.tsv.gz)
- [Build and run provenance](evidence/2026-12-06-p1-263-build.txt)
- [Quality checks](evidence/2026-12-06-p1-263-quality.txt)
- [Capture implementation](../../scripts/reference/inkling_ffn_control_capture.cpp)
- [Verifier](../../scripts/verify_inkling_ffn_multivisit_mix.py)

## Scope boundary

This is pinned upstream CPU reference evidence for two later visits. It does not implement an llm.asm graph/runtime, generation, GPU execution, or performance benchmark. P1.264 will audit the exact control-output to FFN-normalization bridge before joining these visits to the validated C FFN branch.
