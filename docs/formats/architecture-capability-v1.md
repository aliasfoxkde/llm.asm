# Architecture capability v1

**Status:** proposed contract (P1-04). This schema describes the architecture capabilities a model requires from the runtime. It is a planning artifact: no `llm.asm` runtime consumes it yet, and a valid descriptor does not imply model support.

The [JSON Schema](architecture-capability-v1.schema.json) records the attention kinds, MoE routing, loop structure, lookup-table role, speculative methods, state ownership, required kernels and quantization formats for one architecture family. Unknown facts are `null`, never inferred. Each example must cite its evidence source.

## Rules

- `architecture.family` is the stable identifier; `architecture.name` is the upstream-reported name when known.
- `attention.kinds` lists every attention mechanism present; a model with mixed kinds lists all of them.
- `moe` is `null` for dense models. `loop` is `null` for non-looped models. `lookup_table` is `null` when the architecture has no learned n-gram/Engram table.
- `state.slots` is the number of KV/recurrent cache slots the reference allocates for one sequence; `null` when not established.
- `kernels_required` names the operator/kernel families the runtime must provide; it is not a claim that they exist.
- `quantization_supported` lists quantization formats the architecture can be served in; it is not a claim that `llm.asm` supports them.
- `evidence` cites the research or model-card source for every non-`null` fact.

## Examples

- [Qwen4-35B-A3B](../history/evidence/2026-12-20-p1-04-architecture-capability-qwen4.json)
- [LFM2.5-24B-A2B](../history/evidence/2026-12-20-p1-04-architecture-capability-lfm25.json)
- [Inkling-2-Mini](../history/evidence/2026-12-20-p1-04-architecture-capability-inkling.json)
- [Ternary-Bonsai-1.7B](../history/evidence/2026-12-20-p1-04-architecture-capability-ternary.json)

Checked by `scripts/test_architecture_capability.py`.
