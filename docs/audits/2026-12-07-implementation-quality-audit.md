# Implementation and code-quality audit

**Audit date:** 2026-12-07  
**Repository:** `aliasfoxkde/llm.asm`  
**Audit branch:** `planning/inkling-cpu-quant-hybrid-autotune`  
**First source snapshot:** `35598c17a4a7c48f3d5bb79371270795bf3368bd`  
**Live recheck / follow-on branch base:** `8584fd350f6d92b305b9d4aa35b49388cf77e347`  
**Audit type:** remote repository, source, task, branch and workflow review. No local build or hardware execution was performed by this audit.

## Executive assessment

The repository has a credible low-level x86-64 inference foundation and a strong correctness-first engineering culture. Its newer CPU work demonstrates meaningful progress in ISA-safe dispatch, quantization readers and kernels, model-backed numerical validation, recurrent-state operator validation and reproducible microbenchmarks.

The main engineering risk is now **integration and maintainability**, not a shortage of research or isolated operators. A large corpus of validated operators and captured reference boundaries is still not equivalent to a complete model runtime. The detailed Phase 1 checklist remains the source of truth for what has actually been validated.

The recommended next milestone is a **complete CPU Inkling inference vertical slice**, followed by explicit end-to-end parity and quality evidence. In parallel, add reliable CPU regression/CI gates and reduce build/test orchestration complexity without destabilizing the active Phase 1 work. GPU, heterogeneous execution, autotuning, Qwen4/LFM2.5, speculative decoding and mobile work should remain separately gated.

## Refreshed repository snapshot

The initial audit inspected commit `35598c1`. During this review, the active implementation branch advanced to `8584fd3`. The new follow-on branch is based on that refreshed head, not the older audit snapshot.

At the refreshed head:

| Measure | Observed state |
|---|---:|
| Active implementation branch | `planning/inkling-cpu-quant-hybrid-autotune` |
| Ahead of `main` | 684 commits |
| Behind `main` | 0 commits |
| Files changed relative to `main` | 300 |
| Aggregate additions / deletions | +11,372 / −348 |
| Makefile | 3,387 lines; 246,308 bytes |
| Unique Makefile phony targets | 330 |
| Active Phase 1 task at refresh | P1.435, not yet checked |

The branch is called `planning/`, but it carries substantial implementation, verification and build-system changes. Do not treat it as documentation-only or merge it as one indivisible change. The active P1 task file records P1.435 as the next open item: independently verify selected layer-4 IQ2_XXS gate/up expert projections. P1.434's selected IQ4_NL down projections are recorded as validated for the fixed prompt and initial state.

The refreshed branch is not proof of full Inkling inference. The current Phase 1 checklist still describes substantial work as fixed-prompt/reference validation and explicitly withholds complete runtime, cache-writeback, generation, GPU and model-performance claims where those have not passed.

## What is working well

### Correctness and portability discipline

- CPU detection is implemented before optimized inference paths and uses CPUID, OSXSAVE and XGETBV state checks.
- The separate `SAFE_CPU` build protects older x86-64 hosts such as the Xeon X5675 from accidentally executing AVX code.
- Task records distinguish independent-oracle parity, upstream-capture parity, bitwise joins, tolerances and performance-only measurements.
- Quantization and model artifacts are pinned and inventoried rather than inferred from filenames.
- Engineering practices require quality evidence and matched benchmark conditions before promoting optimizations.
- Hardware safety and GPU-lock requirements are documented and must remain hard gates.

### Typed operator and tensor contracts

Representative C interfaces validate tensor rank/type, dimensions, ranges, payload lengths and integer-overflow boundaries. The BF16 mapping path checks the open file's device, inode and size against its expected identity before mapping a read-only range. The MoE and recurrent-state operators have deterministic test surfaces and model-backed reference work.

These are good foundations. Reuse them in the integrated runtime rather than copying them into a second set of loaders and operators.

### Research traceability

The documentation structure, feature matrix, pinned-source references, raw evidence manifests and task-specific reports are strengths. Preserve historical evidence. Improve navigation and reusable tooling rather than deleting history to reduce file counts.

## Principal findings and remediation

| Priority | Finding | Consequence | Required response |
|---|---|---|---|
| Critical | Validated operators and captured graph boundaries are not yet a complete model executor. | No supported full Inkling generation claim. | Finish a source-faithful CPU graph/runtime, recurrent state/cache lifecycle, tokenization and decode path; prove end-to-end parity. |
| High | High-level status is stale relative to the detailed Phase 1 checklist. | Agents can start from obsolete state or repeat work. | Keep task index, current-state memory, roadmap and phase checklist synchronized at handoff/checkpoint boundaries. |
| High | New operator verification is broader than the existing CI gate. | Regressions can escape normal PR checks even when individual task records were once green. | Add deterministic, hardware-free CPU/operator CI and a discoverable regression target. Keep GPU tests in a separately gated lane. |
| High | The Makefile has expanded to 3,387 lines and 330 unique phony targets. | Build orchestration is difficult to discover, review and evolve. | Inventory targets, then split Makefile concerns into included phase/build/test/benchmark fragments while preserving public target names. |
| High | The implementation branch is 684 commits ahead of main and has 300 changed files. | Review and promotion risk; implementation and planning history are mixed. | Use small vertical-slice PRs and explicit promotion gates. Do not merge the whole branch as one opaque batch. |
| Medium | Many narrowly scoped audit/capture/verification scripts create repeated setup and parsing logic. | Maintenance cost and inconsistent validation conventions. | Extract shared artifact, capture, oracle and manifest helpers; retain thin task-specific entry points and historical artifacts. |
| Medium | Some runtime-style operator APIs allocate scratch buffers on each call. | Allocation overhead and nondeterministic latency if moved directly into token hot paths. | Introduce caller-owned or runtime-owned workspaces before production integration; benchmark the integrated path. |
| Medium | Some route-scatter validation uses nested duplicate checks. | Potential quadratic scaling with route count. | Profile representative route shapes; replace with a bounded linear/marking strategy only if deterministic ordering and validation semantics are preserved. |
| Medium | File identity checks based on device/inode/size do not prove contents remain immutable after hashing. | Long-lived mapped tensor views could observe in-place file mutation. | Define and test an explicit immutable-artifact contract, including descriptor lifetime and change detection. |
| Medium | Operator microbenchmarks are more mature than integrated model performance evidence. | Kernel speedups can be mistaken for tokens/s improvements. | Maintain separate operator and end-to-end result classes; claim platform gains only from matched model workloads. |
| Medium | Branch protection was reported disabled for inspected branches. | Mainline promotion can bypass required checks. | Enable required CI/status checks and protect `main` through repository administration. |

### Specific source observations

These observations were made against the initial source snapshot and must be rechecked before changing affected code:

- `shared/cpu_features.asm` has a clear fail-closed dispatch structure. Preserve that boundary as more ISA variants are added.
- `shared/inkling_bf16_runtime.c` provides projection variants and variable-token batching. The generic dispatch API was recorded in P1.359 as benchmark-only at that time; confirm actual production call sites at the current head before claiming integration.
- `shared/inkling_state_mix.c` allocates three temporary buffers per invocation. This is defensible for a validation operator, but should not become a per-token production allocation pattern.
- `shared/inkling_moe_dispatch.c` validates duplicate scatter destinations with a nested scan. Benchmark and test the route-size crossover before optimizing.
- `shared/inkling_bf16_mapping.c` validates file identity before mapping. Extend the integrity contract if the runtime depends on the mapping remaining a stable snapshot after catalog hashing.
- `Makefile` contains long task-specific capture/verification commands and many targets. Keep Make as the public command surface; move complex orchestration into checked scripts or included make fragments.

No confirmed correctness defect was established by this remote static review. These are architectural, maintainability or hardening findings, not claims that existing inference outputs are wrong.

## Runtime readiness boundary

Treat these as separate maturity levels:

1. **Reader/metadata verified:** model metadata and raw tensor layout are understood.
2. **Operator/oracle verified:** an isolated operation matches a defined independent reference.
3. **Model-backed slice verified:** real model payloads and captured inputs exercise a connected, bounded slice.
4. **Runtime integrated:** the normal inference executable loads the model and calls tested operators without capture-fed inputs.
5. **End-to-end validated:** prompt processing, all required graph/state transitions, decode, logits/tokens and quality checks pass on a pinned artifact.
6. **Performance supported:** repeated, matched end-to-end benchmarks establish the claimed workload and target.

Do not promote a capability from one level to the next based only on additional operator tests.

## GPU and platform constraints

- The current PTX guide documents a CC8.0+ path. Tesla V100 is CC7.0 and requires a separate Volta-compatible subset; JIT compilation does not supply missing architecture instructions.
- The RTX 5060 Ti baseline/profile work remains gated by the occupied device state in the recorded inventory. Recheck with the project GPU lock and current telemetry before any workload.
- T5500 V100 expanded load remains gated by unresolved physical power/carrier evidence, including the previously recorded 188 W sample against a configured 150 W limit. Do not run stress tests until cleared.
- Shared host tables, pinned staging, per-GPU caches, expert residency, multi-GPU scheduling and hybrid CPU/GPU execution remain later phases. CPU dispatching work to a VRAM-resident expert does not mean CPU computes against VRAM.
- Qwen4, LFM2.5, Engram, DFlash2 and ARM/mobile are distinct architecture or platform tracks. Do not fold them into the Inkling CPU integration milestone.

## Required remediation order

1. Let the currently authorized Phase 1 scope finish. At the refreshed snapshot P1.435 is open; its successor tasks may change as the agent progresses.
2. Reconcile the live branch, task ledger, current-state memory, roadmap and evidence before starting follow-on work.
3. Establish a deterministic CPU/operator test bundle and CI enforcement.
4. Design and implement the smallest source-faithful Inkling runtime boundary: artifact/catalog views, runtime-owned state/workspace and graph execution.
5. Integrate the model path incrementally, then validate complete prompt-to-token generation against the pinned upstream reference.
6. Run quality and end-to-end performance suites only after correctness gates pass.
7. Refactor build/test orchestration in small compatibility-preserving changes.
8. Reopen GPU, memory residency and autotuning phases only when their prerequisites and physical/occupancy gates are satisfied.

The atomic work is in [Phase 7](../tasks/phase-7-inkling-runtime-integration.md) and [Phase 8](../tasks/phase-8-engineering-quality-ci.md). The execution guard and copy/paste agent instructions are in the [post-current-scope handoff](../handoffs/2026-12-07-post-current-scope-agent-handoff.md).

## Audit limitations

This was a remote, read-only review of GitHub source, branch diffs, task ledgers, documentation and workflow configuration. It did not execute `make`, C/NASM tests, CI jobs, sanitizers, fuzzers or benchmarks. Test successes described above are repository-recorded evidence, not independently rerun results. Current implementation state can change; the follow-on agent must recheck the live branch and current open Phase 1 work before acting.
