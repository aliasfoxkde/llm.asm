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
| Relative-bias attention, sink, Q/K clipping, QKV gate | P1.152/P1.156/P1.157 provide scalar equations and synthetic composition; P1.205 validates model-backed Q clipping/tau; P1.206 captures post-clip Rcur callbacks; P1.207 validates BF16 R projection and clipping | Relative-bias table, sink subtraction/normalization, softmax, and QKV-gate composition remain unvalidated |
| MoE routing/SITU | P1.153/P1.154/P1.179–P1.185 cover scalar equations, route contracts and actual indexed projections | Selection/weighting/SITU/output aggregation are not joined in one model-backed graph visit |

## Completed bounded slice: Q clipping (P1.205)

This selected slice is now complete as P1.205. The pinned graph creates Q with `build_lora_mm(layer.wq, inputs[0])`, reshapes it to `[head_dim, heads, tokens]`, applies per-channel `attn_q_clip` followed by rowwise L2 clipping, and for full-attention layers multiplies by per-token `tau` before calling `cb(Qcur, "Qcur", il)`. The source call sites are in `inkling2.cpp` lines 342–362; the implementation of `clip` is lines 165–170; `tau` is defined at lines 275–277. The actual callback names for the three visit slots are `Qcur-11`, `Qcur-29`, and `Qcur-41`; these were captured and compared to P1.174 raw Q5_K projections at the matching core visits.

The Q weight is Q5_K `[2304,3072]`; Q clip weights are F32 `[128,24]`. P1.174 validates the raw quantized projection through the typed row API, and P1.205 reads the clip range only after full model hash verification. The comparison covers the final prompt token across 24 heads × 128 channels and uses the pinned F32 operation order. For this eight-token fixture, every captured `tau` is exactly 1.0; non-identity tau remains untested.

## Completed bounded slice: R projection and clipping (P1.207)

P1.206 audited the layer-11 relative-position path and captured post-clip `Rcur` at visit names `Rcur-11`, `Rcur-29`, and `Rcur-41`. P1.207 captured each BF16 projection and validated BF16 activation rounding, per-channel clipping and tau. The pinned tensors are BF16 `blk.11.attn_rel.weight` `[2304,384]`, F32 `blk.11.attn_rel_clip.weight` `[16,24]`, and F32 relative bias `[16,1024]`. Metadata sets relative length 16, extent 1024, clip threshold 8.0, and the same tau parameters as Q. P1.175 records three BF16×F32 projection nodes with input `[2304,8]` and output `[384,8]`.

The independent BF16×F32 reference rounds captured F32 activations to BF16 using the pinned round-to-nearest-even conversion before accumulating against the exact model BF16 rows. The final-token projection output matches all three upstream uses within `7.16e-7`; clipped values match the `Rcur` callback within `1.43e-6`. The eight-token fixture's tau remains the identity case. Do not include relative-bias table, sink subtraction, softmax, or QKV gate in P1.207.

## Completed feasibility audit: relative-bias table and sink (P1.208)

P1.208 found the relative-table source operands `node_2010`, `node_4598`, and `node_7703` and the captured matrix outputs `node_2017`, `node_4605`, and `node_7710`. Each padded F32 weight is `[16,1025]`; each table result is `[1025,24,8]`. Captured operands prove the `[16,1024]` model bias is padded by one zero row and that each matmul input equals its Rcur callback output. The BF16 sink projection is also captured for all three occurrences with `[2304,8]` input and `[24,8]` output.

## Completed bounded arithmetic: relative table and sink projection (P1.209)

P1.209 validates all final-token table outputs (24 heads × 1,025 positions) and sink projection outputs for visit slots 11/29/41. Maximum errors are `9.54e-7` for the table and `9.54e-7` for sink. The independent sink reference uses pinned BF16 activation rounding; the table reference uses exact padded F32 model bytes and captured Rcur inputs.

## Current next atomic slice: table-minus-sink broadcast (P1.210)

Capture the `ggml_sub` output that subtracts each head/token sink logit from every relative-table position, then compare its final-token `[24,1025]` values to the P1.209 table/sink inputs with the exact broadcast dimensions and F32 operation order. Keep softmax, QK attention, and full graph composition outside this task.

## Gates and limits

- Keep Q validation separate from K: layer 11 K uses IQ4_XS, whose model-backed decoder/operator path has not been established by P1.174.
- P1.205 maps `Qcur-11`, `Qcur-29`, and `Qcur-41` to the matching P1.174 Q projection occurrences and validates clipping/tau against each callback output.
- P1.206 confirms three BF16 R projection nodes and captures post-clip callbacks; P1.207 validates projection, clipping, and identity tau; P1.208 maps/captures relative-table and sink nodes; P1.209 validates their matrix arithmetic. P1.210 remains for the broadcast subtraction.
- Verify exact source/model identities, clip tensor bytes, channel/head/token layout and pass slots before comparison.
- These operator slices do not pass Stage D, enable whole-model inference, or authorize optimized kernels, GPU/Volta workloads, hybrid scheduling, adapters or performance claims. K clipping still depends on an IQ4_XS path not validated here.
