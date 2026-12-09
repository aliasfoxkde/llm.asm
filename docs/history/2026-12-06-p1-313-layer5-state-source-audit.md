# P1.313 — Layer-5 raw block-state source audit

## Result

The pinned `llama.cpp` graph stores the six-layer block state after layers whose index is divisible by the residual block size. Layer 5 is therefore computed inside the block. At that layer, the graph first adds the prior output to the attention output to form `ffn_inp-5`, then adds the feed-forward output to form `l_out-5`:

```text
ffn_inp-5 = l_out-4 + attn_out-5
l_out-5   = ffn_inp-5 + ffn_out-5
```

Reconstruction must preserve this sequential F32 addition order. The P1.217/P1.218 traces cover nearby attention and residual relationships, while P1.293 identifies `l_out-5` as the captured block-last state at visits 29/41; none capture all three layer-5 operands. Therefore P1.314 can acquire these three tensors from the pinned graph and independently reproduce the block-last state without first implementing layers 0–4.

## Evidence and validation

- Upstream revision: `171527522610996f5f0acf12334e185156ca8f44`.
- Model SHA-256: `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- Source hash, evidence pins, layer metadata and source-order assertions: [audit JSON](evidence/2026-12-06-p1-313-audit.json).
- Deterministic command: `make audit-inkling-ffn-layer5-state-source` — passed.

## Scope boundary

This is a source and capture-lineage audit. It does not calculate any of the layer-5 operands or `l_out-5`, and makes no full-runtime, GPU, or performance claim. GPU1 remains idle under the existing P0.7 physical integration and V100 compute-capability gates.

## Next task

P1.314: add the three layer-5 source operands to the pinned reference capture and verify their F32 residual reconstruction against the existing `l_out-5` oracle.
