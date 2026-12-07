# P1.328 — Layer-0 state and input ancestry audit

## Result

The pinned graph begins with `build_inp_embd(model.tok_embd)` and applies token RMSNorm for token input. At layer 0, which begins a six-layer residual block, it pushes the original layer input into the block-state list and does not add it directly to the attention output. Thus `ffn_inp-0` is the layer-0 attention output and `l_out-0 = ffn_inp-0 + ffn_out-0`.

The pinned model inventory identifies `token_embd.weight` as BF16 with shape `[2304,201024]`; layer 0 is sliding-window attention. P1.326's hash-pinned capture identifies `l_out-0` as an F32 ADD from `ffn_inp-0` and `ffn_out-0`, with identical captured values at slots 29/41.

## Evidence and validation

- Pinned source revision: `171527522610996f5f0acf12334e185156ca8f44`.
- Model SHA-256: `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- Command: `make audit-inkling-ffn-layer0-state-source` — passed.
- Evidence manifest: [P1.328 audit JSON](evidence/2026-12-06-p1-328-audit.json).
- Ruff and Python compilation passed.

## Scope boundary

This is a source and capture-lineage audit only. It does not reconstruct `l_out-0`, run full inference, use a GPU, or measure performance.

## Next task

P1.329 completed the layer-0 operand capture and bitwise reconstruction. P1.330 should feed computed `l_out-0` into the existing layer-1/2/3/4/5 CPU branch.
