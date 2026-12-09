# P3 runtime and measurement gate audit

**Date:** 2026-12-08 UTC  
**Scope:** verify the open Phase 3 tasks against current source, task prerequisites and live host constraints.

## Source-verified boundary

`shared/transformer.asm` remains the Qwen3 `.asmbin` direct-layer path and dispatches the existing Q8_0/Q4_0 formats. `shared/qwen4_ple.{h,c}` is an isolated row-lookup primitive; it is not called by a Qwen4 forward pass. Inkling MoE route/scatter, quantized projection and recurrent-state work remains in isolated components and deterministic capture tests. The existing [P1.167 seam audit](2026-12-05-p1-167-q5-k-runtime-seam-audit.md) and [Inkling2Loop gap contract](../research/2026-12-04-inkling2loop-runtime-gap.md) still describe the current missing loader/forward path. P2.8/P2.9 are bounded Qwen3 dense Volta support only.

The T5500 v7 CPU pilot was observed active at 13:20 UTC with affinity 0–5. Its six physical cores are reserved; the observed exploratory P3.6a sample therefore cannot be promoted to a quiet-host result. RTX P0.10 remains unavailable for project CUDA work because the user service retains most VRAM.

## Task disposition

- **P3.9 — blocked:** quiet-host repeats wait for P0.19b; a model-derived table trace is not available from an `llm.asm` Qwen4 inference call site; RTX comparison remains gated by P0.10.
- **P3.11–P3.12 — blocked:** no target-model MoE runtime call site owns the routed expert weights and consumes GPU/CPU expert outputs. Isolated kernels do not satisfy this acceptance.
- **P3.14 — blocked:** both single-backend expert paths and the model scheduler are prerequisites.
- **P3.15 — blocked:** runtime transfer/cancellation/resource ownership boundaries do not exist, so fault injection must wait for those real integration points.
- **P3.16 — blocked:** no runtime policy controls exist; P5 itself requires stable P4 profiles and supported runtime controls.
- **P3.13 — remains actionable:** the P3.10/P3.10a registry now represents cold loads and resident moves/promotions. Split implementation into bounded host-source loading and separately gated GPU promotion; retain backend ownership, size limits and failure cleanup in each child acceptance.

These are concrete technical/dependency blockers, not task completion claims. No GPU was queried or used for this audit. See the [Phase 3 checklist](../tasks/phase-3-shared-memory-expert-residency.md), [P0.19b live snapshot](2026-12-08-p0-19b-live-integrity-1320.md), [P0.10 gate](2026-12-08-p0-10-live-gate-refresh-1016.md), and [P3.10a move correction](2026-12-08-p3-10a-resident-move-audit.md).
