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
| Relative-bias attention, sink, Q/K clipping, QKV gate | P1.152/P1.156/P1.157 provide scalar equations and synthetic composition; P1.205 validates model-backed Q clipping/tau; P1.206 captures post-clip Rcur callbacks | Raw BF16 R projection and its independent reference are missing; relative-bias, sink, softmax, and QKV-gate composition remain unvalidated |
| MoE routing/SITU | P1.153/P1.154/P1.179–P1.185 cover scalar equations, route contracts and actual indexed projections | Selection/weighting/SITU/output aggregation are not joined in one model-backed graph visit |

## Completed bounded slice: Q clipping (P1.205)

This selected slice is now complete as P1.205. The pinned graph creates Q with `build_lora_mm(layer.wq, inputs[0])`, reshapes it to `[head_dim, heads, tokens]`, applies per-channel `attn_q_clip` followed by rowwise L2 clipping, and for full-attention layers multiplies by per-token `tau` before calling `cb(Qcur, "Qcur", il)`. The source call sites are in `inkling2.cpp` lines 342–362; the implementation of `clip` is lines 165–170; `tau` is defined at lines 275–277. The actual callback names for the three visit slots are `Qcur-11`, `Qcur-29`, and `Qcur-41`; these were captured and compared to P1.174 raw Q5_K projections at the matching core visits.

The Q weight is Q5_K `[2304,3072]`; Q clip weights are F32 `[128,24]`. P1.174 validates the raw quantized projection through the typed row API, and P1.205 reads the clip range only after full model hash verification. The comparison covers the final prompt token across 24 heads × 128 channels and uses the pinned F32 operation order. For this eight-token fixture, every captured `tau` is exactly 1.0; non-identity tau remains untested.

## Current next atomic slice: R projection and clipping (P1.207)

P1.206 audited the layer-11 relative-position path and captured post-clip `Rcur` at visit names `Rcur-11`, `Rcur-29`, and `Rcur-41`. The pinned tensors are BF16 `blk.11.attn_rel.weight` `[2304,384]`, F32 `blk.11.attn_rel_clip.weight` `[16,24]`, and F32 relative bias `[16,1024]`. Metadata sets relative length 16, extent 1024, clip threshold 8.0, and the same tau parameters as Q. P1.175 records three BF16×F32 projection nodes with input `[2304,8]` and output `[384,8]`.

P1.207 should capture each raw `MUL_MAT` input/output, implement a bounded BF16×F32 reference using the hash-verified BF16 tensor range, and compare the last-token output after per-channel scale, rowwise 16-element clipping, and tau to the corresponding `Rcur` capture. The eight-token fixture's tau remains the identity case. Do not include relative-bias table, sink subtraction, softmax, or QKV gate in this task.

## Gates and limits

- Keep Q validation separate from K: layer 11 K uses IQ4_XS, whose model-backed decoder/operator path has not been established by P1.174.
- P1.205 maps `Qcur-11`, `Qcur-29`, and `Qcur-41` to the matching P1.174 Q projection occurrences and validates clipping/tau against each callback output.
- P1.206 confirms three BF16 R projection nodes and captures the post-clip callbacks, but does not validate their projection values or clip equation.
- Verify exact source/model identities, clip tensor bytes, channel/head/token layout and pass slots before comparison.
- These operator slices do not pass Stage D, enable whole-model inference, or authorize optimized kernels, GPU/Volta workloads, hybrid scheduling, adapters or performance claims. K clipping still depends on an IQ4_XS path not validated here.
