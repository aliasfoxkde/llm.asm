# P1.23 — Non-executable Inkling runtime metadata schema proposal

- **Date:** 2026-12-04
- **Task ID:** P1.23
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Skills:** `task-execution`, `docs-maintenance`
- **Scope:** Define and test a versioned metadata-only proposal for Inkling source identity, fixed loop metadata, physical weights and execution visits/state slots. The schema is explicitly non-executable. No tensor payloads, runtime integration, GPU, or benchmark.

## Implementation

Added [`scripts/inkling_runtime_schema.py`](../../scripts/inkling_runtime_schema.py), a deterministic builder/validator. It binds to the pinned model manifest and IQ3_S inventory, validates architecture, file size, layer count, hidden width, fixed loop range/count and gate rank, records the full physical tensor count and inventory hash, and serializes the P1.17 graph order. Each execution visit points at a shared physical weight key and a unique state slot. The schema carries a version and explicit unimplemented architecture features; validation rejects attempts to mark this proposal runtime-executable.

The generated [proposal JSON](evidence/2026-12-04-p1-23-inkling-runtime-schema-proposal.json) contains 24 physical layers, core `[6,18)`, three passes, and 48 ordered visits over 704 indexed source tensors. Its state identities are the existing P1.17 abstraction; cache tensor layouts and attention/recurrent kernels remain unspecified. Unsupported attention/relative bias, recurrent convolution execution, cross-pass controller execution, MoE execution, quant decoding, and tokenizer/template/adapter execution are explicitly listed.

## Validation

- `python3 scripts/test_inkling_runtime_schema.py` — 5 tests passed: unique pass state with shared weights, wrong architecture, state alias rejection, non-executable/unsupported-feature enforcement, and unpinned source rejection.
- `python3 scripts/inkling_runtime_schema.py docs/history/evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json docs/history/evidence/2026-12-04-inkling-model-manifest.json --out docs/history/evidence/2026-12-04-p1-23-inkling-runtime-schema-proposal.json` — passed, 48 visits / 704 physical tensors.
- `python3 -m py_compile scripts/inkling_runtime_schema.py scripts/test_inkling_runtime_schema.py` — passed.
- Helper SHA-256: `fa7276943ed8ae7857ac1e7208b7ad78e4350b7cdb59dd17a8a2d725a6c0c2b4`; test SHA-256: `6f98615c29bf1872a5b9610f1538f967acbdee4322ad2d370e8dba4e74f375f3`; proposal SHA-256: `c10e8941eb2e81470cad3161534f8aaa3564bb151bdd7f96691c1d7beddeb46b`.

## Limits and next task

This is an inspectable schema proposal and indexing validator, not a production format, full source architecture validator, exporter, or runtime. Next P1.24 should extend the metadata-only validator to check every required Inkling tensor family and architecture metadata against the complete inventory, with negative mutations for missing/extra/incorrect type/shape. Only after that coverage is proven should payload conversion be scoped. GPU and hybrid gates remain closed.
