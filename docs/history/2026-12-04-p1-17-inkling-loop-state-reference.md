# P1.17 — CPU-only Inkling2Loop state-slot reference

- **Date:** 2026-12-04
- **Task IDs:** P1.17 complete; production Inkling inference remains unimplemented
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `ba78b72`
- **End commit:** `87ba509` (CPU loop state-slot reference, tests and P1.17 task state)
- **Skills:** repository `task-execution` and `docs-maintenance`
- **Tools:** Python 3.13 `unittest`, `py_compile`, shell, Git
- **Scope:** encode and validate only the pinned loop's physical-layer visit order and state-slot mapping. No model payload, assembly kernel or GPU work.

## Result

Added [a pure reference model](../../scripts/inkling_loop_reference.py) for the pinned Inkling-2-Mini configuration: 24 physical layers, loop core `[6,18)`, three fixed passes and gate rank 64. It models the prelude once, the shared-weight core three times, and the suffix once. That yields 48 layer visits and 48 separate attention/recurrent state slots. A core physical layer retains the same weight ID on every pass while its state slots differ (for example, physical layer 9 maps to state slots 9, 27 and 39).

The reference rejects invalid layer ranges, pass indices, repeated prelude/suffix use and varying loop counts. This is a loop-indexing oracle, not an inference implementation or parity result against model activations.

## Validation

- Three deterministic unit tests passed: pinned visit/slot counts and ordering, shared core weight IDs with isolated state slots, and fail-closed invalid/varying loop inputs.
- `py_compile` passed for the reference and test files.
- The pinned values and semantics are sourced from [P0.11b research](../research/2026-12-04-inkling2loop-runtime-gap.md) and the pinned llama.cpp `inkling2-loop.cpp` implementation.
- No model weights were read; no benchmark, GPU call, kernel rewrite or runtime support claim was made.

**Next atomic task:** P1.18 — encode CPU-only cross-pass input/message-bank and controller math semantics with deterministic synthetic tests, still without assembly kernel changes or accelerator execution.
