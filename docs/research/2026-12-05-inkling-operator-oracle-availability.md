# Inkling runtime operator-oracle availability

- **Date:** 2026-12-05
- **Task:** P1.149
- **Pinned implementation source:** ggml-org/llama.cpp commit `171527522610996f5f0acf12334e185156ca8f44`, the commit named by the repository's existing Inkling runtime-gap research and used for its CPU reference runs.

## Findings

The pinned upstream implementation is available as an authoritative source for equations and operation order:

- [`inkling2.cpp`](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2.cpp) defines graph-level residual mixing (`mix_stack`, `mix`), recurrent convolution (`convolve`), cross-pass controller (`control`), attention and expert routing. The relevant source begins around lines 150, 180, 222 and 253 respectively.
- [`inkling2-loop.cpp`](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2-loop.cpp) defines the 24-layer/three-pass visit construction, prior-pass bank selection, physical-weight aliases and per-visit state slots.
- The repository's [`inkling_logits_fixture.cpp`](../../scripts/reference/inkling_logits_fixture.cpp) uses public llama.cpp APIs and emits token IDs, greedy tokens and top-16 final logits. It does not emit intermediate operator tensors.
- Existing P1.17/P1.18 references cover loop-state assignment and a cross-pass controller/mixing transcription, but there are no checked intermediate outputs from the pinned upstream runtime for attention, convolution/recurrent state, residual mixing or top-8 routing.

## Decision

Authoritative equations and operation order are source-pinnable; upstream numeric intermediate fixtures are not present in the checked repository evidence. Stage D therefore remains gated until a deterministic oracle suite is added. Build that suite in small slices against the exact pinned equations and deterministic synthetic inputs, recording source locations, inputs, outputs, tolerances and reset behavior. Do not infer all-layer correctness from final-logit fixtures, and do not start optimized kernels.

## Next task

P1.150 — add deterministic source-backed scalar reference fixtures for the controller and residual-mixing primitives, starting from P1.18 and the pinned `control`, `mix_stack` and `mix` equations. Validate literal expected vectors with independent hand calculations and mutation tests. Later atomic tasks must cover convolution/state, attention and top-8 routing before stage D can pass.
