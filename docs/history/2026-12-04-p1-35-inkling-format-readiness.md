# P1.35 — Inkling source format readiness matrix

- **Date:** 2026-12-04
- **Task ID:** P1.35
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Skills:** `task-execution`, `docs-maintenance`
- **Scope:** Reconcile all 15 raw types in the 704-tensor IQ3_S inventory with current source decoders, project v3 layouts, and actual Q8_0 evidence. No tensor payload access, inference, GPU, or benchmark.

## Readiness matrix

The [machine-readable matrix](evidence/2026-12-04-p1-35-inkling-format-readiness.json) records every source type and tensor count. Counts reconcile to 704:

- **F32:** 478 tensors readable/representable as v3 F32; Inkling tensor identity and architecture are not mapped.
- **BF16:** 57 tensors widen to F32; only synthetic byte-exact conversion tests exist.
- **Q8_0:** 11 tensors decode and repack to project split-row Q8. All 11 payloads matched the compiled C transcription bit-for-bit; one real row passed production AVX2 matmul. No full export/runtime mapping exists.
- **Q2_0:** 3 tensors have an existing decoder, but the converter rejects `inkling2_loop` at its Qwen3-only architecture guard; no Inkling mapping exists.
- **Other quantized types:** 155 tensors across IDs 12–14 and 16–23 have no decoder in the current converter.
- **Q4_0:** zero source tensors. Project Q4_0 is an output format only, not a direct source type in this model.

Current project v3 storage supports F32, split-row Q8_0, and Q4_0. Type readability is not model readiness. The existing v3 descriptor IDs and single physical-layer traversal cannot encode Inkling's loop visits/state, and attention/recurrent/MoE, tokenizer/template and adapter paths remain unsupported. P0.7 V100 physical safety and P0.10 RTX occupancy/lock execution gates remain closed; GPU/hybrid work stays closed.

## Next task

No speculative decoder/kernel is selected from this matrix. P1.36 should be an architecture-readiness review against the P1.23 schema, P1.24 full metadata contract, P0.11c reference logits, and remaining P0 hardware gates. It must identify whether a CPU-only complete model data path can be specified without unsupported assumptions before authorizing full-model conversion or inference.

## Evidence

- [Format readiness JSON](evidence/2026-12-04-p1-35-inkling-format-readiness.json), SHA-256 `00883e50169a3ceee9105fb21792e5d67517f0fa3e716f6af9094dd8f121ef3d`.
- Type source mapping: [P1.20](2026-12-04-p1-20-inkling-format-map.md); actual Q8 source decoding: [P1.34](2026-12-04-p1-34-all-q8-oracle-parity.md); complete architecture gap: [Inkling2Loop research](../research/2026-12-04-inkling2loop-runtime-gap.md).
