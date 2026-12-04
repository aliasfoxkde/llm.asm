# P1.21 — Metadata-only Inkling layer mapping slice

- **Date:** 2026-12-04
- **Task ID:** P1.21
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Skills:** `task-execution`, `docs-maintenance`
- **Scope:** Specify one bounded mapping from the official Inkling GGUF's physical core layer 6 query/controller tensor names to P1.18 reference roles. The checked-in source is the P1.19 header-only inventory. No tensor payloads, model inference, kernel, GPU, or benchmark were used.

## Mapping

The layer-6 slice contains 13 tensors: one `msg_query.weight`, and down/gain/forget matrices for q/k/v/ffn. Every source descriptor is GGML F32 (ID 0). The artifact records each exact source name, shape, absolute offset and byte count, with a proposed `.asmbin` v3 F32 descriptor (`dtype_id=1`, `layout_id=1`). These are format-level destination fields only: the current fixed Qwen3 tensor ID inventory has no Inkling loop IDs, so `runtime_tensor_id` is deliberately `unassigned`.

Mapping evidence: [layer-6 mapping JSON](evidence/2026-12-04-p1-21-inkling-layer6-mapping.json). It is derived from the independently cross-checked [official IQ3_S metadata inventory](evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json). The existing [P1.19 validator](../../scripts/check_inkling_loop_tensors.py) validates the complete query/controller contract over all 12 core layers, including exact names, shapes, types, metadata, and absence of extra loop tensors.

## Validation and limits

The mapping has 13 unique roles and 13 unique source tensor names. Shapes/types were checked against the P1.19 inventory validator and its negative fixtures; no offset was used to read payload bytes. This does not define the complete Inkling descriptor inventory, does not assign a runtime ID, and does not establish model loading or inference support. The next prerequisite is a metadata-only full-loop tensor ID/topology schema before any exporter integration or payload conversion.
