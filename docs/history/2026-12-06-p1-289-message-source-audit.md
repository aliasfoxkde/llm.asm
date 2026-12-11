# P1.289 — raw source audit for the loop-message state stack

## Result

The pinned `mix_stack` implementation reshapes `list.back()` and applies RMSNorm with epsilon `1e-6`. When the list contains multiple tensors, it appends the recursively built earlier stack. The loop passes the prior-pass `bank` as the first mix argument and the prior-pass terminal output as `bank_out`; the graph starts with `mix_stack({bank_out})` and concatenates `mix_stack(bank)` before it.

The P1.287 captured stack is `[2304,2,8,1]`. One state is contributed by `bank_out`; the other is the single tensor in `bank`. Therefore the next bounded raw connector consists of two pre-normalization F32 tensors, each reshaped to `[2304,1,8,1]`, at slots 29/41. The layer-11 message query remains catalog-bound and selected at query index 3.

## Evidence

- [Machine-readable audit](evidence/2026-12-06-p1-289-audit.json)
- [Quality checks](evidence/2026-12-06-p1-289-quality.txt)
- [Audit script](../../scripts/audit_inkling_loop_message_sources.py)
- [Pinned source](https://github.com/ggml-org/llama.cpp/tree/171527522610996f5f0acf12334e185156ca8f44)

## Boundary and next work

This is a source and tensor-shape audit. The raw bank and bank_out values are not captured or computed yet. P1.290 will capture those values and verify the C RMS operation against the P1.287 normalized stack. No full runtime, GPU, or performance result is claimed; the T5500 at `192.168.0.203` remains unreachable.
