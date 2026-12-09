# P1.364 — Layer-0 attention join audit

## Result

The pinned upstream source confirms layer 0 computes Q/K/V and Rcur from the same normalized `inputs[0]` path for the initial SWA prompt, then forms the learned sink projection, padded relative-bias table, table-minus-sink tensor, indexed fused attention, attention gate, output projection, and post-attention convolution in that order.

The P1.332, P1.335, P1.338 and P1.341 captures each contain the normalized `[2304,8]` input. All 18,432 F32 values are bitwise identical across Q, K, V and relative projection captures. The source-backed catalog confirms the required layer-0 tensor types, shapes and bytes; see [audit JSON](evidence/2026-12-07-p1-364-audit.json).

## Exact remaining join

The existing evidence validates Q/K/V projections and the BF16 relative projection plus clipping in separate captures. No same-run layer-0 record yet joins:

1. `attn_sink_proj` output and the F32 zero-sink tensor;
2. the padded relative-bias × Rcur matmul output;
3. the table-minus-sink SUB result;
4. the layer-0 `FLASH_ATTN_EXT` Q/K/V, mask, indices, sink, bias and output;
5. the attention gate and `attn_out` callback.

The existing P1.211 tracer hard-codes three layer-11 table producers (`node_2010`, `node_4598`, `node_7703`) and visits 0–2; it does not select physical layer 0. P1.211/P1.212 arithmetic remains useful as an independent reference, but its node fixtures cannot substitute for the missing layer-0 same-run ancestry bridge.

## Next capture

P1.365 should parameterize or extend the pinned CPU callback tracer to select physical layer 0, visit 0, on the same fixed eight-token prompt. Capture the sink, padded table, subtraction, fused attention operands/output, gate and `attn_out` in one run; validate source ancestry, exact tensor shapes, finiteness, source/model hashes and callback coverage. Keep operator arithmetic and full runtime claims out of that capture task.

**Scope:** source-verified audit and bitwise bridge only. No new payload read, GPU work, graph execution in `llm.asm`, full inference or performance claim.
