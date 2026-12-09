# P1.22 — Inkling loop topology versus current `.asmbin` descriptors

- **Date:** 2026-12-04
- **Task ID:** P1.22
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Skills:** `task-execution`, `docs-maintenance`
- **Scope:** Compare the full pinned Inkling metadata topology and source-backed loop semantics with the current `.asmbin` v3 descriptor identity and execution traversal. Metadata only; no tensor payload reads, inference, kernel work, GPU activity, or benchmarking.

## Result

The existing v3 schema cannot encode Inkling loop execution. It has exactly 14 stable tensor IDs: global embedding/final norm/LM head and 11 fixed roles per physical layer (`input_norm`, `q_norm`, `k_norm`, `post_norm`, q/k/v/o projections, gate/up/down projections). Descriptor indexing fixes the table at one embedding, 11 descriptors for each `n_layers`, final norm, and optional LM head. The transformer traverses physical layers once in increasing order. There is no execution-visit ID, recurrent state kind, loop range/count, cross-pass message role, convolution state, relative/sink attention role, or expert-routing descriptor.

The pinned Inkling artifact declares 24 physical layers and fixed core `[6,18)` repeated three passes. Its metadata inventory contains loop query/controller tensors for 12 core physical layers, and its ordinary layer inventory also contains Inkling-specific attention/convolution/relative/sink and expert tensors. The P1.17 reference requires 48 core visits with independent per-visit state slots while sharing physical weights. A single descriptor per physical layer plus the current one-pass traversal cannot express this. Reusing the 24 layer slots would silently collapse pass-specific state and omit cross-pass control; mapping Inkling names onto the 11 Qwen3 roles would also omit or misrepresent required tensors.

## Decision and next task

Do not extend the current v3 descriptor IDs with an ad hoc alias. The next bounded task is P1.23: write and test a versioned metadata-only Inkling runtime schema proposal covering architecture identity, physical tensors, execution visits, per-visit state-slot mapping, loop metadata, and explicit rejection of unrepresented attention/MoE features. Keep payload conversion and inference gated until that schema is reviewed against pinned upstream source and a complete tensor inventory. This is a proved design blocker, not a hardware-safety blocker; CPU-only schema work can continue.

## Evidence

- Current schema and fixed IDs: `scripts/asmbin_metadata.py` (`TENSOR_IDS`, descriptor entry, and validation), `shared/tensor_metadata.asm` (IDs 1–14 and canonical index arithmetic), and `shared/transformer.asm` (single `l = 0 .. n_layers - 1` traversal).
- Source model topology and missing runtime requirements: [Inkling2Loop runtime gap research](../research/2026-12-04-inkling2loop-runtime-gap.md).
- Pinned official loop/controller metadata: [P1.19 contract](2026-12-04-p1-19-inkling-loop-tensor-contract.md), [layer-6 slice](evidence/2026-12-04-p1-21-inkling-layer6-mapping.json), and [full IQ3_S metadata](evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json).
- CPU-only execution/state reference: [P1.17](2026-12-04-p1-17-inkling-loop-state-reference.md) and [P1.18](2026-12-04-p1-18-inkling-control-reference.md).

## Limits

This records why the current schema is insufficient; it does not create a replacement schema or claim a completed Inkling data path. GPU safety blockers and missing project runtime/model quality evidence remain unchanged.
