# P1.213 — Post-attention layer-11 path audit

## Result

Pinned upstream source shows the validated fused attention output flows through an elementwise sigmoid gate, an output projection, and a recurrent attention-output convolution before callback `attn_out`:

1. `cur = build_attn(...)` produces the fused attention result.
2. `build_lora_mm(layer.wqkv_gate, inputs[0])` is passed through sigmoid and multiplied elementwise with the attention result.
3. `build_lora_mm(layer.wo, cur)` projects 3,072 channels to the 2,304-wide residual stream.
4. `convolve(..., layer.attn_post_conv, ..., offset=2*n_embd_k_gqa)` applies and stores the recurrent short convolution.
5. `cb(cur, "attn_out", il)` is the model callback boundary after all three operations.

The pinned runtime map has three layer-11 occurrences, corresponding to graph orders 175/176, 440/441, and 792/793 for the gate/output projections. Gate map shape is weight `[2304,3072]`, input `[2304,8]`, output `[3072,8]`; output projection is weight `[3072,2304]`, input `[3072,8]`, output `[2304,8]`. Existing P1.195/P1.198/P1.200/P1.203 evidence supplies the attention-output convolution filter, state slice/visit dispatch, and continuity contracts.

## Evidence and method

- Source revision: llama.cpp `171527522610996f5f0acf12334e185156ca8f44`.
- Source: `build/p1-165-upstream/src/models/inkling2.cpp:379-385`.
- Model SHA256: `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- Model-backed graph map: `docs/history/evidence/2026-12-05-p1-175-matmul-runtime-map.json`.
- Layer-11 attention-output convolution across passes and state continuity: P1.200 and P1.203 evidence.
- Three visit slots for the validated flash nodes are 11/29/41 (P1.188/P1.195/P1.211).
- [Pinned source excerpt](evidence/2026-12-05-p1-213-source.txt), [contract JSON](evidence/2026-12-05-p1-213-contract.json).

## Boundary

This is a source/metadata feasibility audit only; it adds no runtime or arithmetic correctness claim for the gate, output projection, or their composition with attention. It does not claim complete generation, adapter behavior, semantic quality, target-system performance, GPU support, or hybrid scheduling.

## Next task

P1.214 — capture the attention gate preactivation, sigmoid output, gated attention tensor, output projection, and `attn_out` convolution at slots 11/29/41. Validate the gate and output projection against independent references, and validate the convolution using the existing state-slot/slice harness. Preserve the exact same upstream context and fixed prompt across captures.
