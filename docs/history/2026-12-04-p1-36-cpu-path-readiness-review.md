# P1.36 — Review readiness of an Inkling CPU model data path

- **Date:** 2026-12-04
- **Task ID:** P1.36
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Skills:** `task-execution`, `docs-maintenance`
- **Scope:** Review existing source-backed semantics, reference logits, full metadata inventory, format matrix, and non-executable schema. No code, payload, inference, GPU, or benchmark work.

## Decision

**A complete CPU-only Inkling data path is not yet specified.** The project has enough evidence for isolated metadata, state-indexing, controller-math, and Q8 conversion slices, but not enough for model conversion or inference. This is an architecture/format readiness result, not a hardware-safety result.

## Evidence-backed gaps

1. **Graph/runtime semantics:** P1.17–P1.18 model visit order and selected controller equations; they do not cover the full production forward graph, attention families, recurrent convolution update, MoE routing/weight dispatch, or cache reset/prefill/decode parity. The fixed Qwen3 traversal cannot represent 48 visits; P1.22 records this.
2. **Schema:** P1.23's versioned proposal intentionally remains non-executable and does not define actual cache tensor shapes, all state namespaces, all 704 runtime tensor identities, or loader behavior.
3. **Tensor mapping:** P1.24 checks every source record against the pinned metadata baseline, but only the query/controller slice has architectural role contracts. P1.21 left runtime IDs explicitly unassigned.
4. **Formats:** P1.35 reconciles 15 types/704 tensors. Eleven quantized types across 155 tensors still lack source decoders; Q2_0 is decoded but the current converter rejects `inkling2_loop`; F32/BF16 readability does not solve role mapping. Q8_0 conversion is independently verified but covers only one representation family.
5. **Tokenizer/adapter/output behavior:** P0.11c has short upstream base/adapter fixtures, but this fork has no Inkling Jinja/tokenizer integration or LoRA apply path; the short fixture is not a quality gate.
6. **CPU acceptance:** no `llm.asm` Inkling load, first-token/logit parity, prompt/decode cache parity, quality test, or end-to-end CPU performance run exists on either target.

The source-backed gap and upstream file references are collected in [Inkling2Loop runtime research](../research/2026-12-04-inkling2loop-runtime-gap.md). The complete quantization and hardware status is in [P1.35](2026-12-04-p1-35-inkling-format-readiness.md) and the [Phase 0 checklist](../tasks/phase-0-source-hardware-model-baseline.md).

## Next safe task

P1.37 should produce a source-backed architecture execution contract for every layer family and stateful operator, mapping exact upstream graph operations to tensor families and state requirements. It should fail closed where the pinned source or metadata does not support an exact mapping. Do not convert the full model or implement kernels until the contract covers the complete graph, state, tokenizer, adapter, and output behavior. GPU and hybrid paths remain behind P0.7/P0.10.
