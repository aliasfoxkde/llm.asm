# Pinned Inkling short-convolution source contract

**Date:** 2026-12-05  
**Status:** source-verified against llama.cpp commit `171527522610996f5f0acf12334e185156ca8f44`; scalar C transition tested, graph integration not implemented.

## Contract used by P1.191

- [`inkling2.cpp`, `graph::convolve`](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2.cpp#L1409-L1470) takes the prior `n_conv - 1` values per channel from recurrent history, concatenates current sequence tokens, and stores the final history tail. The input `x` is arranged with time at dimension zero and channels at dimension one. Dynamic taps are reshaped as `[n_conv, n_heads, n_tokens]`; each tap multiplies the matching per-head channel window. The output adds the original current input and applies `1/sqrt(((dynamic ? 2 : 1)*n_conv)+1)`.
- [`ops.cpp`, `ggml_compute_forward_ssm_conv_f32`](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-cpu/ops.cpp#L10076-L10128) makes the static filter order explicit: for each channel it accumulates `s[tap + channel*(n_conv-1+n_tokens)] * weight[tap + channel*n_conv]` in increasing tap order, using F32 accumulation.
- [`llama-graph.cpp`, recurrent convolution state store](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-graph.cpp#L4278-L4300) is the separate graph-side state-write path. P1.191 reproduces the mathematical tail transition locally but does not execute this GGML graph operation.

## Local representation

P1.191's state row is channel-major with time-fast history (`channel * history_len + time`), matching the GGML view strides. Its static filter is `[channel][tap]`, tap-fast. Current input/output are `[token][channel]`. Dynamic taps flatten as `[token][head][tap]`, matching GGML's `[tap, head, token]` dimensions with tap fastest; one head's tap value is shared across its `channels / heads` channels. One call processes a single sequence row; callers provide isolated rows/slots from the P1.190 state owner.

The operator is baseline-safe scalar C. Its bounded test checks two channels and heads, two tokens, both static-only and dynamic paths, state advancement, channel-offset isolation, slot isolation, and invalid bounds/head geometry. The test does not establish production graph parity, model outputs, or performance.

P1.192 subsequently validated the static FFN post-convolution path using a pinned upstream callback on the exact IQ3_S model. Its source weight bytes matched a full-hash-verified GGUF tensor range; see the [model-backed validation report](../history/2026-12-05-p1-192-model-backed-static-convolution.md). At that point dynamic model-backed taps remained unvalidated.

P1.193 validated a model-backed full-attention K path with eight heads. The BF16 projection bytes and F32 static filter matched hash-checked GGUF ranges; captured activations matched the independently transcribed dynamic graph equations across eight prompt tokens. The paired V channel slice remains the next task; see the [P1.193 report](../history/2026-12-05-p1-193-dynamic-convolution.md).

The pinned [`inkling2.cpp` call sites](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2.cpp#L344-L346) place K at offset 0 and V at `n_embd_k_gqa`; the attention-output convolution uses `2*n_embd_k_gqa` ([line 384](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2.cpp#L384)), and FFN output uses `2*n_embd_k_gqa+n_embd` ([line 420](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2.cpp#L420)). P1.195 encodes these role boundaries in a metadata-backed planner and checks them against all 24 physical-layer tensor descriptors. For layer 5 the half-open slices are `[0,1024)`, `[1024,2048)`, `[2048,4352)`, and `[4352,6656)`.

The pinned [`inkling2.cpp` call sites](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2.cpp#L344-L346) place K at offset 0 and V at `n_embd_k_gqa`; the attention-output convolution uses `2*n_embd_k_gqa` ([line 384](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2.cpp#L384)), and FFN output uses `2*n_embd_k_gqa+n_embd` ([line 420](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2.cpp#L420)). P1.195 encodes these role boundaries in a metadata-backed planner and checks them against all 24 physical-layer tensor descriptors. For layer 5 the half-open slices are `[0,1024)`, `[1024,2048)`, `[2048,4352)`, and `[4352,6656)`.

## Follow-up

Next, bind the convolution's physical-layer tensor metadata and per-visit recurrent-state slices to this operator, then compare captured intermediate outputs against the pinned upstream model. Keep model inference and performance claims deferred until the complete loop graph and all preceding operators are executable.
