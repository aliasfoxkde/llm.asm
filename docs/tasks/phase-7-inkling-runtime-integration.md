# P7 — Inkling CPU runtime integration and end-to-end validation

**Purpose:** connect the validated Phase 1 model-backed operator slices into a real, source-faithful CPU inference runtime. This phase must not begin until the current owner-authorized Phase 1 scope is complete or explicitly checkpointed.

**Architecture rule:** implement the smallest executable model path for the pinned Inkling artifact. Prefer validated existing operators and readable sequential execution over speculative general-purpose graph infrastructure.

## Entry gate

- [x] **P7.0 — Confirm post-Phase-1 handoff readiness.** Refresh the live implementation branch; verify the owner-authorized Phase 1 scope is closed or checkpointed, no active P1 task is abandoned, model/source hashes and reference commands are available, and GPU safety/occupancy gates remain respected. Record exact branch/commit and the first active task. **Acceptance:** a dated readiness note links the exact checklist and artifacts; no implementation starts before this passes. **Done 2026-12-13:** [readiness note](../history/2026-12-13-p7-0-inkling-runtime-readiness.md) confirms P1 closed (474 items, 0 open), P8 complete (24/24), branch `stable` at `3da7cd3f`, Inkling IQ3_S artifact verified (SHA-256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`, 11,425,259,648 bytes, `inkling2_loop` architecture, 704 tensors), CPU-only phase (no GPU gates). First active task: P7.1.

## Runtime foundation

- [x] **P7.1 — Reconcile the selected model execution contract.** Consolidate pinned upstream graph order, tensor-role map, loop topology, quantization types, tokenizer/template, state layout and input/output shapes into one versioned runtime contract. **Acceptance:** every required tensor and operator role has a source reference, dimensions/type, ownership/lifetime and validation boundary; unresolved assumptions are explicit. **Done 2026-12-13:** [Execution contract](../planning/2026-12-13-p7-1-inkling-execution-contract.md) consolidates artifact identity (SHA-256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`), GGUF structure (704 tensors, `inkling2_loop`), quantization type distribution, validated layer-4 operator roles from P1.422-P1.435, and unresolved assumptions (complete graph order, loop topology, tokenizer/template, state layout, input/output shapes).
- [ ] **P7.2 — Bind the validated artifact catalog to a runtime-owned model object.** Reuse existing catalog and verified range-reader work; define open/hash/validate/close ownership and reject unknown required tensors, truncated ranges, duplicate roles or mismatched artifact identity. **Acceptance:** model-backed loader tests verify all required roles and failure-atomic behavior without capture-fed tensor values.
- [ ] **P7.3 — Define bounded tensor-view and mapping lifetime APIs.** Specify the owner of each fd/mapping/view, range validity, unmap order, concurrent-read rules and behavior if the backing artifact changes. **Acceptance:** tests cover range overflow, truncation, invalid type/layout, premature close, repeated map/unmap and integrity change detection.
- [ ] **P7.4 — Add a reusable runtime workspace contract.** Size request/sequence scratch from model and batch metadata; eliminate unbounded or hidden per-token allocation from the integrated path. **Acceptance:** workspace sizing overflow checks, reuse/reset tests, failure behavior and allocation instrumentation pass.
- [ ] **P7.5 — Add a minimal source-faithful execution plan.** Represent the selected model's actual layer order, operator parameters, tensor views, state transitions and loop visits without creating a generic graph compiler. **Acceptance:** plan inspection lists all required operators/edges and matches pinned source/tensor-role inventory; invalid or unsupported nodes fail before execution.

## CPU graph integration

- [ ] **P7.6 — Integrate one complete initial-state layer through the runtime.** Connect its input state, attention projections, normalization/clipping, relative logits, fused attention, gate, output projection, convolution/residual, FFN mixer, router and selected experts using runtime-owned views/workspace. **Acceptance:** one command executes the layer with no capture-fed intermediate values and matches independent/reference boundaries for the same fixed prompt.
- [ ] **P7.7 — Extend the executor across all physical layers and attention variants.** Use each layer's actual tensor metadata and source-defined operation sequence; do not assume all layers share one projection/attention format. **Acceptance:** every layer's required roles are consumed exactly once per visit and all available layer-boundary outputs match the pinned reference.
- [ ] **P7.8 — Implement recurrent/loop execution and cache state mutation.** Connect loop-controller inputs, recurrent convolution histories, state-slot addressing, cache reads/writes and pass ordering. **Acceptance:** later visits are computed from runtime-produced state; tests cover initial state, updates, reset/replay, two-pass and full configured loop behavior, slot isolation and no stale reads.
- [ ] **P7.9 — Integrate prompt encoding and exact conversation/template contract.** Use the pinned tokenizer and template, including special tokens, positions, batch semantics and stop-token rules. **Acceptance:** reference token IDs and prompt positions match for fixed fixtures, empty/Unicode/multi-message prompts and boundary lengths.
- [ ] **P7.10 — Implement autoregressive decode through the same runtime.** Add one-token decode, logits handoff, greedy sampling first, then existing supported sampling options and stop conditions. **Acceptance:** prefill-plus-decode matches full recompute/reference on fixed cases; no capture-fed logits, cache positions or state are used.
- [ ] **P7.11 — Add a supported command/API entry point for the integrated CPU runtime.** Keep the existing Qwen3 path unchanged; make model selection explicit and unsupported families fail clearly. **Acceptance:** normal CLI/server invocation loads the pinned Inkling artifact and performs generation; Qwen3 regressions remain unchanged.

## End-to-end validation and support promotion

- [ ] **P7.12 — Validate end-to-end logits and greedy token parity.** Compare model-backed runtime outputs against pinned upstream at input, intermediate-layer, final-logit and generated-token boundaries. **Acceptance:** documented per-boundary limits, expected token IDs, repeatability and a machine-readable validation manifest.
- [ ] **P7.13 — Validate state, context and failure behavior.** Test empty and multi-token prompts, multi-turn, reset, context limits, repeated decode, stop tokens, malformed artifacts, allocation failures and request cancellation. **Acceptance:** deterministic regression suite passes without state leakage or partial writes.
- [ ] **P7.14 — Run model-quality evaluation on the integrated runtime.** Use pinned prompts and a declared perplexity/logit/semantic evaluation protocol; distinguish quantization drift from graph or state errors. **Acceptance:** report includes baselines, quality deltas, sample counts, hashes, configuration and limitations; no unsupported quality claim.
- [ ] **P7.15 — Establish end-to-end CPU performance baselines.** Benchmark prompt processing, prefill, decode, concurrency, context, memory/RSS and latency on named CPU targets with matched upstream settings. **Acceptance:** multiple interleaved repetitions, raw samples, dispersion and provenance; operator-only figures are not presented as tokens/s.
- [ ] **P7.16 — Promote only the proven Inkling CPU capability.** Update `docs/FEATURES.md` and usage/release documentation with exact model revision, formats, CPU ISA, context and limitations. **Acceptance:** every support statement points to P7 evidence and no capture/oracle-only capability is advertised as runtime support.

## References

- [Post-current-scope integration plan](../planning/2026-12-07-post-current-scope-runtime-integration-and-quality-plan.md)
- [Implementation quality audit](../audits/2026-12-07-implementation-quality-audit.md)
- [Phase 1 CPU/quantization checklist](phase-1-cpu-dispatch-quantization.md)
- [Inkling CPU runtime boundary research](../planning/2026-12-05-inkling-cpu-runtime-boundary.md)
- [Benchmark protocol](../benchmarks/README.md)
