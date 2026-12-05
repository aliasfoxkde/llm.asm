# P1.199 — Model-backed convolution chunk continuity and reset

- **Date:** 2026-12-05
- **Result:** complete; all five available model-backed convolution captures pass through bulk, chunked, and reset/replay execution.
- **Method:** initialize the checked graph visit's state slice from captured upstream history; run the eight captured tokens in one call; clear only the selected visit slot, restore the same captured history, then run two consecutive four-token calls; clear/restore again and replay all eight tokens.
- **Checks:** bulk and chunked F32 outputs match bitwise; reset/replay outputs match bitwise; final recurrent history equals the captured sequence tail; every nonselected graph state slot remains zero; all elements outside the planned slice remain at their sentinel. Existing source-equation tolerances still pass.
- **Coverage:** layer-0 FFN post-convolution; layer-5 full-attention K and V; layer-5 attention post-convolution; layer-5 FFN post-convolution. Exact model digest and tensor ranges continue to be verified.
- **Evidence:** [five capture sequence validations](evidence/2026-12-05-p1-199-model-sequence-validation.txt), [static verifier tests](evidence/2026-12-05-p1-199-static-tests.txt), [dynamic verifier tests](evidence/2026-12-05-p1-199-dynamic-tests.txt), [documentation checks](evidence/2026-12-05-p1-199-docs-check.txt), and refreshed P1.192/P1.193/P1.194/P1.196 JSON evidence.
- **Boundary:** this proves scalar state continuity using captured activations in a standalone harness. It does not execute the full model graph or its own token-by-token model callback, and makes no generation, adapter, quality or performance claim.
- **Next:** P1.200, validate distinct captured core-pass convolution visits and their separate state slots (complete).
