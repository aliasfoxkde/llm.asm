# Stage D operator coverage and next capture audit

- **Date:** 2026-12-05
- **Pinned source:** llama.cpp `171527522610996f5f0acf12334e185156ca8f44`, checked out under ignored `build/p1-165-upstream`.
- **Purpose:** select a bounded model-backed operator slice after P1.192–P1.203 completed convolution capture, slice planning, role/visit binding, reset/continuity, and core-pass shared-state checks.

## Coverage status

| Operator group | Current evidence | Remaining gap |
|---|---|---|
| Q5_K/Q4_K/Q6_K/IQ4_NL matrix projections | P1.173–P1.185 capture and validate observed projection uses, including quantized MoE routes | Not composed with the subsequent attention/controller/state operations in a full graph visit |
| K/V/attention-post/FFN-post convolution | P1.192–P1.203 validate captured tensors, all four role slices, three core passes, reset/chunk continuity and shared-state ownership | Not integrated with the preceding attention/MoE graph or an end-to-end model runtime |
| Controller and residual mixing | P1.150/P1.155 provide scalar source equations and synthetic composition | No multidimensional model-backed controller/residual intermediate comparison |
| Relative-bias attention, sink, Q/K clipping, QKV gate | P1.152/P1.156/P1.157 provide scalar equations and synthetic composition | No model-backed attention intermediate capture/composition |
| MoE routing/SITU | P1.153/P1.154/P1.179–P1.185 cover scalar equations, route contracts and actual indexed projections | Selection/weighting/SITU/output aggregation are not joined in one model-backed graph visit |

## Selected next atomic slice

Validate `Qcur` for physical layer 11 across passes 0, 1 and 2. The pinned graph creates Q with `build_lora_mm(layer.wq, inputs[0])`, reshapes it to `[head_dim, heads, tokens]`, applies optional per-channel `attn_q_clip` followed by rowwise L2 clipping, and for full-attention layers multiplies by per-token `tau` before calling `cb(Qcur, "Qcur", il)`. The source call sites are in `inkling2.cpp` lines 342–362; the implementation of `clip` is lines 165–170; `tau` is defined at lines 275–277. `llama_context::graph_get_cb` names callback tensors `Qcur-11`, and P1.174 already captured the raw Q5_K `blk.11.attn_q.weight` projection and activation for each core pass at the final prompt token.

The Q weight is Q5_K `[2304,3072]`; Q clip weights are F32 `[128,24]`. P1.174 validates the raw quantized projection through the typed row API, and the exact model hash/catalog reader can validate the clip range. A new pinned CPU callback can capture `Qcur-11` at each of its three occurrences. The bounded comparison is the last prompt token across 24 heads × 128 channels, using the actual position-derived `tau` and source F32 operation order.

## Gates and limits

- Keep Q validation separate from K: layer 11 K uses IQ4_XS, whose model-backed decoder/operator path has not been established by P1.174.
- Compare raw Q projection output to the P1.174 use with matching physical layer/pass and prompt; then apply the source Q clip and tau equations and compare with the callback output.
- Verify exact source/model identities, clip tensor bytes, channel/head/token layout and pass slots before comparison.
- This single operator slice does not pass Stage D, enable whole-model inference, or authorize optimized kernels, GPU/Volta workloads, hybrid scheduling, adapters or performance claims.
