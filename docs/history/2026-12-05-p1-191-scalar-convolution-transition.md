# P1.191 — Scalar Inkling convolution/state transition

**Date:** 2026-12-05  
**Status:** Complete for the bounded scalar single-sequence transition.

## Result

Added `inkling_conv_apply`, a baseline-safe scalar C implementation of the pinned static short convolution, optional dynamic per-head taps, residual addition/scaling, and recurrent-history advancement. It operates on one row/slot in the P1.190 F32 state owner, honors a channel offset and leaves other channels and loop slots unchanged. Input ordering and tap accumulation are recorded in the [source contract](../research/2026-12-05-inkling-convolution-source-contract.md).

Deterministic C cases cover two channels/heads and two tokens with static-only and dynamic taps, compare outputs to hand-calculated source equations, and check final state, channel/slot isolation, and invalid channel/head arguments. An initial dynamic expected value was arithmetically wrong; after correcting that fixture expectation, `make test-inkling-conv` passes and `audit_isa.py --no-avx` reports no VEX/AVX instructions. The independent P1.190 state test and documentation checks also pass; see [test evidence](evidence/2026-12-05-p1-191-convolution-tests.txt).

## Boundary

This is an operator-level scalar reference, not model inference. No GGUF tensors or graph visits feed the API yet; it has no KV state, adapter application, token generation, quality result, or performance claim. The user-requested NVIDIA/Intel/Tinygrad reference audit remains in [P1.158 research](../research/2026-12-05-nvidia-intel-tinygrad-audit.md); its dispatch-aware measurement and bounded, correctness-first tuning recommendations remain applicable after runnable end-to-end paths exist.

## Next task

P1.192 — bind source-validated convolution tensor descriptors and per-visit state slices to the scalar transition, then validate a captured model-backed intermediate. Do not infer full graph support from this slice.
