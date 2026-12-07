# P1.372 — Layer-0 `attn_out` to `ffn_inp` join

The pinned Inkling graph source passes `cur` to the `attn_out` callback. At layer index 0, the block-start condition saves `inpSA` in `blocks` and leaves `cur` unchanged; source then assigns that same `cur` to `ffn_inp`. The callback formats the tensor name in place, so the corrected P1.369 trace's final node name `ffn_inp-0` is consistent with both callbacks receiving one graph tensor.

The deterministic validator verifies pinned model and source hashes, corrected P1.369 capture identity, model/revision identity, explicit positions 0–7, visit 0 and cache slot 0. It passes and records the F32 `attn_out` payload digest in [validation JSON](evidence/2026-12-07-p1-372-validation.json). Re-run with `make test-inkling-layer0-ffn-input-join`.

**Scope:** source-backed graph identity and branch selection for layer 0, fixed eight-token prompt and initial cache state. This does not execute the FFN residual mixer, normalization, expert routing, full model, GPU path or performance benchmark.

**Next atomic work:** P1.373 — capture and validate the layer-0 post-join residual mixing and reshape boundary before FFN normalization.
