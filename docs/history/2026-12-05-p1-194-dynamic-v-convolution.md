# P1.194 — Model-backed dynamic V convolution/state slice

**Date:** 2026-12-05  
**Status:** Complete for physical layer 5 dynamic V convolution.

## Result

Extended the pinned upstream callback fixture to capture either K or V paths. Captured layer 5's `blk.5.attn_v_conv.weight` F32 static filter and `blk.5.attn_v_conv_proj.weight` BF16 projection weights/input/output for the fixed eight-token prompt. Both filter and BF16 projection bytes match exact bounded ranges from the full-hash-verified IQ3_S GGUF. The full-attention visit resolves to state slot 5 and V channel offset 1024 (`n_embd_k_gqa`).

The scalar transition matched the independent source-equation F32 calculation across 8,192 output values with maximum error `3.814697265625e-6` at tolerance `2e-5`. The final three current tokens match the updated V recurrent history exactly; the adjacent K history slice was prefilled with a sentinel and remained unchanged. Negative verifier tests reject wrong slots, descriptor drift and malformed/duplicate captures. See the [machine result](evidence/2026-12-05-p1-194-validation.json), [compressed raw capture](evidence/2026-12-05-p1-194-dynamic-v-conv-trace.tsv.gz), [runtime log](evidence/2026-12-05-p1-194-upstream-capture.txt), [build provenance](evidence/2026-12-05-p1-194-capture-build.txt), [test log](evidence/2026-12-05-p1-194-verifier-tests.txt), and [K-mode regression check](evidence/2026-12-05-p1-194-k-mode-regression.txt).

## Boundary

This validates one actual dynamic V-convolution use inside an upstream CPU prompt-prefill graph. It does not implement full Inkling execution, apply adapters, generate tokens, establish output quality or measure performance. K/V slices are distinct; deriving all per-layer convolution slices is P1.195.
