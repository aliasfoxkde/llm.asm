# P1.193 — Model-backed dynamic full-attention convolution

**Date:** 2026-12-05  
**Status:** Complete for physical layer 5 dynamic K convolution.

## Result

Added a pinned llama.cpp callback fixture that captures both `blk.5.attn_k_conv.weight`'s raw `SSM_CONV` input/filter/output and `blk.5.attn_k_conv_proj.weight`'s BF16 projection payload, input and F32 dynamic taps for the fixed eight-token prompt. It captures 1,024 K channels with eight heads and three prior history values per channel. The selected layer is full-attention and maps to state slot 5 at channel offset 0.

The verifier checks both tensor descriptors against the pinned catalog; verifies the entire model SHA before reading bounded static/dynamic weight ranges; matches captured filter bytes and BF16 projection bytes exactly; and passes captured current/history/filter/taps through the P1.191 scalar transition. An independent F32 equation implementation combines the upstream static SSM_CONV result with dynamic per-head taps in source tap order, then applies residual scaling. Across all 8,192 output elements, the maximum absolute error is `3.814697265625e-6` against tolerance `2e-5`. Recurrent history matches the captured sequence tail. Negative tests cover malformed/duplicate fields, projection shape drift and wrong visit/state-slot binding; a separate source-equation unit test checks two-head/two-token tap indexing.

See the [machine result](evidence/2026-12-05-p1-193-validation.json), [compressed upstream trace](evidence/2026-12-05-p1-193-dynamic-conv-trace.tsv.gz), [capture runtime log](evidence/2026-12-05-p1-193-upstream-capture.txt), [build/provenance log](evidence/2026-12-05-p1-193-capture-build.txt), and [verifier test log](evidence/2026-12-05-p1-193-verifier-tests.txt).

## Boundary

This validates one actual dynamic K-convolution use inside the upstream prompt-prefill graph. It does not implement full Inkling graph execution, validate dynamic V convolution, apply adapters, generate tokens, establish output quality or measure performance. P1.194 covers the paired dynamic V path and its distinct recurrent channel offset.
