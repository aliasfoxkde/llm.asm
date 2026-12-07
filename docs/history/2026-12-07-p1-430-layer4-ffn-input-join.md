# P1.430 — Layer-4 attention residual bridge into `ffn_inp`

**Date:** 2026-12-07. **Result:** the layer-4 attention residual join matches the source-ordered F32 reference bitwise.

The positioned CPU graph capture records 48 fused-attention callbacks, `attn_out-4`, the block input `l_out-3`, the selected residual add `ffn_inp-4`, and the final `ffn_inp` tensor. The captured `attn_out-4` is bitwise identical to P1.429. Both attention-output and FFN-input callbacks are requested and observed once. The pinned model source confirms the selected residual branch and callback contract.

Across all 18,432 values, source-ordered F32 addition of the block input and attention output matches captured `ffn_inp-4` bitwise (maximum error 0). Command: `make test-inkling-layer4-ffn-input-join`. Capture ran on the T5500 Xeon X5675 CPU0 with one inference thread and CUDA hidden. GPU0 retained its 14,855 MiB user allocation; GPU1 was free. No GPU execution or performance result is claimed.

This is a fixed-prompt, initial-state graph slice. Subsequent recurrent FFN state mixing, MoE execution, cache mutation, generation and full-model runtime remain separate work.

Evidence: [validation](evidence/2026-12-07-p1-430-validation.json), [capture](evidence/2026-12-07-p1-430-ffn-input-join.tsv.gz), [T5500 state](evidence/2026-12-07-p1-430-t5500-state.txt), and [capture/verifier](../../scripts/reference/inkling_layer4_ffn_input_join_capture.cpp).

**Next:** P1.431 — validate layer-4 FFN state mixing and normalization.
