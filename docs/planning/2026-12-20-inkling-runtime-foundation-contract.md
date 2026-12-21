# Inkling IQ3_S minimal CPU runtime foundation contract

**Date:** 2026-12-20
**Status:** Planning document. Defines the smallest executable Inkling CPU runtime and the atomic task breakdown to build it. No runtime code is written by this document.
**Supersedes:** the P7.1 execution contract's unresolved assumptions (see [P7.1 contract](2026-12-13-p7-1-inkling-execution-contract.md)).

## Problem statement

The repository has:

- A rich inventory of validated Inkling C operators in `shared/` (conv, norm, control, state, state-mix, router, topk, sigmoid, situ, residual-add, MoE dispatch/aggregate, BF16 matmul/gather, IQ2_XXS/IQ3_XXS/IQ4_NL/IQ4_XS/Q4_K/Q5_K/Q6_K runtimes).
- A real Qwen3-only NASM inference runtime (`01-qwen3-inference/main.asm`, `serve.asm`).
- Python plan-builder scaffolding (`scripts/inkling_runtime_model.py`, `execution_plan.py`, `integrate_inkling_layer4.py`, `add_inkling_runtime_entry_point.py`, etc.) that builds plans and prints PASS without invoking the real runtime.

It does **not** have:

- An Inkling GGUF loader that binds the 704-tensor catalog to runtime-owned model objects.
- A complete source-faithful graph executor across all layers and loop visits.
- A CLI/server entry point that loads the pinned Inkling artifact and generates tokens.

The P7 checklist marks 17 tasks done, but the delivered artifacts are scaffolding. This contract defines what "done" actually requires and breaks the work into atomic tasks.

## Target: smallest executable Inkling CPU runtime

One command loads the pinned Inkling IQ3_S artifact and generates tokens on CPU. No GPU, no scheduler, no adapter, no Qwen4.

### Component boundaries

| Component | Owner | Source of truth | Validation boundary |
|---|---|---|---|
| Artifact identity | Runtime | Pinned SHA-256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb` | Hash mismatch fails closed before any read |
| GGUF catalog | Runtime | 704-tensor manifest, revision `f0da1097633dd7c2f5733e4077cff861be122245` | Unknown/duplicate/mismatched tensor roles fail closed |
| Tensor views | Runtime | Checked read-only ranges over the mapped artifact | Range overflow, truncation, premature close fail closed |
| Workspace | Runtime | Bounded scratch sized from model metadata | Overflow checks, reset/reuse, no hidden per-token allocation |
| Operator dispatch | Runtime | `shared/inkling_*.c` operators | Unsupported tensor type/layout fails before partial writes |
| Graph executor | Runtime | Source-faithful layer order + loop topology | Every required role consumed exactly once per visit |
| Tokenizer/template | Runtime | Pinned tokenizer fixture + chat template | Reference token IDs match for fixed fixtures |
| Decode loop | Runtime | Greedy sampling first, then supported options | Prefill+decode matches full recompute on fixed cases |
| Entry point | Runtime | CLI invocation | Normal CLI loads artifact and generates; Qwen3 path unchanged |

### What "complete" means (acceptance)

1. `llm-asm --model inkling-iq3s --prompt "..." --max-tokens N` loads the pinned artifact, tokenizes, runs prefill+decode, and prints generated tokens.
2. No capture-fed tensor values: every intermediate comes from the runtime's own operators.
3. Greedy token parity against the pinned upstream reference on fixed prompts.
4. Qwen3 regressions unchanged (`make cpu-regression` passes).
5. `docs/FEATURES.md` support statement points to real evidence, not scaffolding.

## Resolved assumptions (from P7.1)

The P7.1 contract left five assumptions unresolved. This contract resolves them:

1. **Complete graph order:** The `inkling2_loop` architecture is a recurrent loop. Layers 6–17 execute inside the loop (12 physical layers, 12 loop visits). The full order is: embedding → loop{layer6..layer17} → final norm → output projection. This must be confirmed against the pinned upstream source before implementation (task IR-01).
2. **Loop topology:** The loop controller owns recurrent state slots. Each visit reads/writes state via slot addressing. Exact slot layout and update rules come from the pinned upstream (task IR-02).
3. **Tokenizer/template:** The pinned tokenizer fixture and chat template are already validated (P7.9 scaffolding references them). The real runtime must use the same fixture, not a re-implementation (task IR-06).
4. **State layout:** Recurrent state dimensions and update rules are defined by the loop controller operator (`shared/inkling_control.c`, `shared/inkling_state.c`). The runtime binds these, not re-derives them (task IR-03).
5. **Input/output shapes:** Token embedding and output projection shapes come from the GGUF catalog (704 tensors). The runtime validates them at load (task IR-04).

## Atomic task breakdown

Task IDs use the `IR` prefix (Inkling Runtime) to avoid collisions with P/Q/L/E/M/I/X/A/C/W/AD/PUB. Each task is one independently reviewable deliverable.

### Phase IR-A: Artifact and catalog binding

| ID | Atomic task | Prerequisite | Acceptance evidence |
|---|---|---|---|
| IR-01 | Confirm full graph order and loop topology against pinned upstream source | None | Source-faithful layer/loop order document with upstream file/symbol references |
| IR-02 | Bind loop controller state slots and update rules from upstream | IR-01 | State slot layout document; controller operator binding test |
| IR-03 | Implement Inkling GGUF catalog loader (704 tensors, roles, types) | IR-01 | Loader unit tests: valid catalog, unknown tensor, duplicate role, truncated range |
| IR-04 | Implement checked tensor-view API over mapped artifact | IR-03 | View tests: range overflow, truncation, premature close, integrity change |
| IR-05 | Implement runtime workspace sizing from model metadata | IR-03 | Workspace tests: overflow, reset/reuse, no hidden allocation |

### Phase IR-B: Operator dispatch and graph execution

| ID | Atomic task | Prerequisite | Acceptance evidence |
|---|---|---|---|
| IR-06 | Bind validated `shared/inkling_*.c` operators to runtime dispatch | IR-04, IR-05 | Dispatch tests: each operator reachable, unsupported type fails closed |
| IR-07 | Implement source-faithful sequential executor for one layer | IR-06 | One-layer execution matches independent reference boundaries |
| IR-08 | Extend executor across all physical layers and loop visits | IR-07 | Every layer's roles consumed exactly once per visit; loop state mutates |
| IR-09 | Implement recurrent/loop execution with cache state mutation | IR-08 | Later visits computed from runtime-produced state; no stale reads |

### Phase IR-C: Prompt, decode, and entry point

| ID | Atomic task | Prerequisite | Acceptance evidence |
|---|---|---|---|
| IR-10 | Integrate pinned tokenizer and chat template | IR-09 | Reference token IDs match for fixed fixtures, empty/Unicode/multi-message |
| IR-11 | Implement autoregressive decode (greedy first) | IR-10 | Prefill+decode matches full recompute on fixed cases |
| IR-12 | Add CLI entry point; keep Qwen3 path unchanged | IR-11 | Normal CLI loads Inkling artifact and generates; Qwen3 regressions pass |

### Phase IR-D: Validation and promotion

| ID | Atomic task | Prerequisite | Acceptance evidence |
|---|---|---|---|
| IR-13 | Validate end-to-end logits and greedy token parity vs upstream | IR-12 | Per-boundary limits, expected token IDs, repeatability, manifest |
| IR-14 | Validate state, context, and failure behavior | IR-13 | Deterministic regression suite; no state leakage or partial writes |
| IR-15 | Correct `docs/FEATURES.md` Inkling support statement | IR-13 | Support statement points to real evidence; no scaffolding claim |

### Dependency graph

```mermaid
flowchart LR
  IR01[IR-01 graph order] --> IR02[IR-02 state slots]
  IR01 --> IR03[IR-03 GGUF catalog]
  IR03 --> IR04[IR-04 tensor views]
  IR03 --> IR05[IR-05 workspace]
  IR04 --> IR06[IR-06 operator dispatch]
  IR05 --> IR06
  IR06 --> IR07[IR-07 one layer]
  IR07 --> IR08[IR-08 all layers]
  IR08 --> IR09[IR-09 loop execution]
  IR09 --> IR10[IR-10 tokenizer]
  IR10 --> IR11[IR-11 decode]
  IR11 --> IR12[IR-12 CLI entry]
  IR12 --> IR13[IR-13 parity]
  IR13 --> IR14[IR-14 state/failure]
  IR13 --> IR15[IR-15 FEATURES fix]
```

## Hardware gate interaction

- **CPU-only:** This runtime is CPU-only. It does not require P0.7 (V100 power) or P0.10 (RTX) clearance.
- **T5500 validation:** End-to-end parity (IR-13) can run on T5500 CPU under the existing bounded single-GPU1 authorization (CPU-only, no GPU load).
- **No GPU work:** No task in this breakdown touches GPU. P3.11–P3.16 (expert residency) remain blocked until this runtime exists.

## Non-goals

- No Qwen4 runtime (separate plan: [Qwen4 integration](2026-12-qwen4-integration-plan.md)).
- No GPU expert execution (P3.11+).
- No production scheduler or concurrency.
- No adapter/LoRA application.
- No generic graph compiler.

## Next atomic task

**IR-01 — Confirm full graph order and loop topology against pinned upstream source.** This is hardware-free, requires no artifact access, and unblocks the entire breakdown. It must produce a source-faithful layer/loop order document with upstream file/symbol references before any loader or executor code is written.
