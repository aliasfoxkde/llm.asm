# Agent handoff — Caffeine planning review

**Branch:** planning/caffeine-runtime-poc-2026-12  
**Mode:** review and refinement only; do not begin runtime implementation in this pass.  
**Execution gate:** start after the user's currently active llm.asm work has been merged and stable is the current integration point.

## 1. Objective

Review and refine the proposed Caffeine architecture and Basalt-first proof-of-concept plan. Establish whether the quickest credible MVP is a narrowly patched Basalt experiment followed by extraction of validated contracts into a new low-level runtime.

The deliverable for this pass is a concise, evidence-backed review and a prioritized implementation proposal. Do not turn this branch into a broad implementation effort.

## 2. Integration preflight — mandatory

When the active branches are complete:

1. Confirm the current working tree is clean and preserve any uncommitted work.
2. Fetch the latest remote refs.
3. Confirm all in-flight work that the user intends to merge has landed on stable.
4. Compare stable against main and record the resulting relationship.
5. Rebase this planning branch onto the latest stable, or recreate it from latest stable and reapply only these Caffeine documents if that is cleaner.
6. Preserve branch history and existing research; do not force-push over remote work.
7. Re-read the current versions of all linked planning/research branches because their contents may have changed since this branch was created.

This branch was initially created from stable while stable was three commits ahead of main. That is a historical creation fact, not a claim about the integration state when this handoff is executed.

## 3. Required source review

Review the current llm.asm source, not just documentation. Map:

- model loading and artifact manifests;
- Qwen4 support status and any architecture-specific implementation;
- current CPU/NASM execution and NVIDIA driver/PTX backend;
- GPU kernel launch and memory ownership;
- KV allocator, prefix cache, snapshots, and session lifecycle;
- sampler and target verification path;
- draft model/speculative path, if present;
- request/server execution, cancellation, and telemetry;
- current test, benchmark, and correctness harnesses.

Review these planning branches as inputs, reconciling rather than blindly merging:

- planning/inkling-dflash2-rtx5060ti
- planning/qwen4-lfm25-engram-platform-2026-12
- research/adapter-aligned-speculation-engram
- research/prefill-decode-state-architecture-2026-12
- planning/benchmark-platform-webapp-crossplatform-2026-12
- planning/post-p1-runtime-integration-quality-2026-12

Identify stale, duplicate, conflicting, or unsupported claims. In particular, verify the existing R35/R36 cooperative work-graph design and whether the current repository has any usable Qwen4/loop/LoRA implementation at all.

## 4. Basalt audit — answer before proposing a patch

Inspect the exact Basalt version the user is running and the source/build available for the intended experiment. Establish:

1. Is the target model supported in the exact build?
2. Is the loop-adapter wrapper supported natively or through a documented plugin?
3. Can the trained middle-block repetition be implemented without rewriting unrelated inference paths?
4. Are the required per-pass recurrent/attention/mixer/carry states represented correctly?
5. Can LoRA composition be applied to the effective target?
6. Is there a usable target verifier and correct speculative-decoding path?
7. Can telemetry expose prompt, thinking, answer, total generated tokens, per-token time, and end-to-end task time?
8. What changes would be needed to instrument acceptance by position and draft/verify/rollback cost?
9. What are the source/license and patch redistribution constraints?

Use the least invasive viable path: existing extension point first, small isolated patch second, separate reference wrapper third. If the model's trained loop-state semantics cannot be represented cleanly, stop and report the blocker instead of approximating the architecture.

Do not assume Basalt supports arbitrary LoRA routing or loop adapters merely because it supports the base model or a speculative drafter.

## 5. Review deliverables

Produce:

### A. Feasibility verdict

Choose one:
- **GO:** clean supported extension surface; low-risk PoC.
- **GO WITH PATCH:** small, isolated patch required; patch scope and maintenance cost bounded.
- **ALTERNATE WRAPPER:** Basalt is not the right host for loop semantics; use the loop adapter's supported runtime as the reference.
- **NO-GO:** correctness, licensing, source availability, or state semantics make the approach unsound.

Support the verdict with exact paths/APIs, source commits, and risks.

### B. Basalt PoC plan

Provide the smallest ordered set of changes needed to compare stock and looped Qwen4. Keep the first experiment fixed-depth and single-target. Do not add dynamic routing, multiple domain adapters, multi-GPU scheduling, or candidate-tree speculation simultaneously.

### C. Runtime extraction map

Map validated components into Caffeine boundaries:
- artifact identity/manifest;
- architecture adapter and recurrent-state contract;
- versioned target/draft state manager;
- TargetExecutor and exact verifier;
- Drafter and speculation controller;
- cooperative WorkGraph and WorkerPolicy;
- memory planner;
- request-level controller/router;
- serving/telemetry.

Classify each item as reusable from current llm.asm, a new abstraction, model-specific code, or out of scope.

### D. Benchmark plan

Define workloads, quality gates, model hashes, baselines, repetitions, telemetry, and exact break-even formulas. Distinguish:
- per-token speed;
- thinking-token reduction;
- total generated tokens;
- end-to-end wall-clock task time;
- committed target tokens/sec;
- multi-session aggregate throughput.

Use the controlled scorecard figures rather than describing the result as simply 44% more per-token cost: stock XHigh averages 2,164.5 tok/s and T=3 averages 1,209.5 tok/s, so T=3 has 44.1% lower throughput and about 1.789× time per token. Under a simplified decode-only model, a one-third total-token ratio would imply about 1.68× speedup; a 48.9% thinking-token reduction implies about 8.6% lower decode time. These are sensitivity calculations, not end-to-end predictions. Verify total generated tokens and wall-clock from matched tasks. See the scorecard: https://github.com/jasontitus/loopedqwen/blob/main/docs/SCORECARD_QWEN4_35B.md.

### E. Refined implementation roadmap

Prioritize vertical slices, acceptance criteria, and dependencies. Include an explicit stop/go gate before any production runtime rewrite.

## 6. Proposed implementation order after review approval

The following is a proposal, not authorization to start it in this review pass:

1. Freeze Basalt and Qwen4 reference artifacts/configuration.
2. Reproduce target-only baseline and add missing telemetry.
3. Prove one fixed trained loop profile with correct state semantics.
4. Run held-out task-quality and end-to-end latency evaluation.
5. Add a single request-boundary domain LoRA experiment if a real compatible adapter exists.
6. Train/validate one drafter against the effective adapted+looped target, then measure exact verification and committed throughput.
7. Implement one state ABI / snapshot / rollback vertical slice in the low-level runtime.
8. Implement one cooperative task graph for a measured bottleneck with serial differential testing.
9. Add explicit single-stream and multi-stream serving policies only after the execution contracts are sound.
10. Extract Caffeine as a separate repository only after ownership, licensing, compatibility, and release boundaries are agreed.

## 7. Required engineering constraints

- Never replace the serial correctness reference.
- Do not commit unverified output; target verification is authoritative.
- Keep loop depth, reasoning effort, adapter identity, drafter choice, GPU stream count, cooperative workers, and session concurrency independently represented.
- Select domain adapters at request boundaries initially; no mid-generation adapter switching.
- Cache keys must include the complete target identity and exact prefix/position semantics.
- Branch state must have explicit ownership and atomic rollback/commit.
- Optimize committed end-to-end throughput, not acceptance rate alone.
- No unsupported linear-scaling or 2×/3× speedup claims.
- No wholesale merge of large divergent planning branches.
- Every implementation slice requires a correctness test, benchmark, and concise documentation update.
- Keep user work intact; do not force-push, rewrite unrelated branches, or merge without authorization.

## 8. Hardware assumptions

Use the RTX 5060 Ti 16 GB Blackwell workstation as the first acceptance target.

The AMD Radeon PRO V620 32 GB and the two V100 16 GB GPUs in the Dell T5500 are optional secondary research resources. Their support and performance must be verified independently; they are not substitutes for the primary target and must not block the MVP.

Do not assume VRAM pools across GPUs. Do not require a second Blackwell GPU.

## 9. Completion report format

Return a concise report containing:

1. Integration state and refreshed base commit.
2. Feasibility verdict for Basalt and exact evidence.
3. State/loop architecture findings and any correctness blockers.
4. Minimal PoC patch plan and estimated change surface (no time estimate).
5. Benchmark matrix and acceptance gates.
6. Caffeine extraction map.
7. Updated branch/file list and commit(s).
8. Explicit next decision required from the user.

Stop after the review and refined plan. Do not begin the implementation phase in the same pass.
