# P1.312 — Computed initial state through the CPU FFN branch

## Result

Extended the integrated controller/FFN verifier to optionally derive the initial raw block state from the pinned GGUF. It uses the P1.311 SSE2 assembly gather on the eight prompt-token IDs, then baseline-safe C RMSNorm and learned token weighting. The verifier checks the calculated state against the P1.293 capture before substituting it into the raw three-state FFN mix. P1.309's computed current residual remains enabled in the same run; the layer-5 block state remains capture-fed.

The branch then computes and checks the normalized state stack, loop-message/controller outputs, FFN norm weighting, router logits/probabilities/bias/top-k/gather/normalization and selected expert path. The downstream projection, weighted aggregation, recurrent convolution and replay gates pass.

## Validation

`INKLING_MODEL=/nas/Temp/llm.asm-models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf make test-inkling-initial-token-state-mix` passed. The P1.312 manifest records both slots 29/41, exact source/model/capture identities, computed-input flags, bitwise controller/RMS/weight/mix gates and downstream branch evidence.

The run took approximately 16.5 minutes. `/proc` reported roughly 68 GB cumulative read volume for the 11.4 GB GGUF; nested catalog and branch validation repeatedly reopen and verify model ranges. This is a validation-harness I/O issue to address before adding more nested stages. Ruff, py_compile, deterministic SSE2 gather tests, the existing C RMS/norm tests, documentation checks and `git diff --check` pass.

See [the validation manifest](evidence/2026-12-06-p1-312-validation.json).

## Scope boundary

This validates a connected CPU branch, not full Inkling inference, GPU execution or performance. The `l_out-5` block state and current residual operands remain captured. No GPU workload was run; GPU1 is idle, but the repository's P0.7 physical gate and V100 CC7.0 versus current PTX CC8.0+ gate remain.

## Next task

P1.313: trace the `l_out-5` producer through the pinned graph and choose the smallest layer-0-to-5 source-derived computation boundary.
