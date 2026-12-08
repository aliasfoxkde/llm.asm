# Upstream lineage, algorithm references and backend portability roadmap

**Status:** proposed parallel workstream  
**Baseline:** active fork commit 359734b109ef27b5ef96dc46b8298fe3fde613da  
**Source pins:** [source-lock.json](../source-lock.json)  
**Task authority:** U1/U2/U3/U4 files under docs/upstream/tasks/

## Objective

Create a sustainable process for tracking architectural upstream, extracting algorithms from high-value inference systems, and avoiding accidental coupling between the fork's PTX backend and upstream's newer SASS/NVRM engine.

The second agent should improve source observability, algorithmic knowledge and future port quality without taking ownership of the active CPU/GPU implementation, Inkling runtime, CI or device testing. This branch is a research/tooling lane, not a request to implement another inference backend.

## Delivery principles

1. **Pin first.** Record full commit IDs, branch names, remote URLs, licenses and capture dates. Branch names are mutable.
2. **Classify before porting.** Summarize commits and source areas before reading diffs deeply.
3. **Inspect the actual implementation.** README claims are navigation. A design decision needs exact source paths, tests, license and target constraints.
4. **Extract algorithms, not framework code.** Write the algorithm, data structures, state transitions, mathematical contract and invariants. Reimplement independently in NASM/PTX only when justified.
5. **Keep proven paths intact.** CPU and PTX behavior remain the fork's reference paths. SASS and new algorithm experiments remain isolated.
6. **Separate compatibility layers.** Device CC, PTX ISA, driver version, SASS target, host driver API, artifact format, quantization, tokenizer, architecture graph and model quality are different axes.
7. **Do not duplicate active task trackers.** Existing P0/P1/P2/P3/P7/P8 checklists and PR #1/#2/#3 remain authoritative for their scopes.
8. **No hardware contention.** This lane uses source/static analysis and offline tests. GPU and T5500 load tests are out of scope.

## Workstream architecture

### U0 — live source and ownership reconciliation

Refresh local fork main, active implementation branch, immediate PTX lineage, architectural upstream and open PRs. Confirm no task or file ownership conflicts. Store immutable source IDs and a short overlap map.

### U1 — source drift observability

Implement a read-only local Git analyzer that:
- accepts a repository path and explicit refs;
- computes ancestry/merge-base/ahead/behind where histories allow;
- reports unrelated histories rather than inventing a relationship;
- classifies changed paths into stable subsystem areas;
- emits versioned, deterministic JSON;
- never checks out, merges, rebases, resets, cherry-picks or edits the worktree;
- never fetches by default.

### U2 — compatibility inventory

Publish a matrix for each target covering:
- CPU/GPU model, exact ID where known, CC and ISA;
- PTX module version/target, SASS image target and driver baseline;
- host driver interface, memory model, launch and synchronization;
- model artifact/container format and quantization types;
- architecture tensor roles, state/cache requirements, tokenizer and adapters;
- evidence class, from source inspection through E2E and measured performance.

Reuse the existing P2 capability and Volta audits rather than creating a competing GPU task list.

### U3 — architecture decision and port readiness

For each candidate subsystem, record source repo/commit/file paths, algorithmic insight, hardware assumptions, dependencies, license, active-scope conflict, expected value, implementation cost, validation oracle, rollback and recommendation.

Deliver an ADR choosing keep, adapt, prototype, defer or reject. Default to PTX primary and selective algorithmic reimplementation. A separate SASS backend requires an explicit go decision and separate owner-approved implementation branch.

### U4 — algorithmic systems research

Perform detailed study of:
- Basalt: Inkling semantics, mixed quantization, expert placement, CPU/GPU overlap, cache management, prompt loan, multi-GPU peer/split, slot scheduling and DFlash/DSpark.
- vLLM: paged KV, continuous batching, chunked prefill, prefix caching, KV offload ownership and expert load balancing.
- llama.cpp: GGUF/tensor semantics, quantized kernels, MoE CPU-share/direct-I/O cache and speculative methods.
- tinygrad: tensor IR, JIT graph execution, scheduling/BEAM search, custom-kernel eligibility and DSpark verification.
- LiteRT/LiteRT-LM: out-of-tree NPU plugin ABI, compilation/dispatch split, fallback, metadata-gated accelerator paths and Android packaging.

U4 outputs algorithm contracts and transfer assessments; no production feature implementation.

## Milestones and gates

| Milestone | Scope | Deliverable | Gate |
|---|---|---|---|
| U0 | Refresh baseline and ownership | Source lock, active task snapshot and overlap map | No overlap with active phases or open PRs |
| U1 | Upstream drift tooling | Analyzer, JSON schema, fixtures, read-only proof | Offline tests; clean worktree/ref immutability |
| U2 | Device/backend/format matrix | Compatibility reports and evidence references | Every claim pinned and evidence-labelled |
| U3 | Port decision | ADR and candidate ledger | Explicit go/no-go and rollback boundary |
| U4 | External algorithm research | Five deep-dive research notes, transfer matrix and design questions | Each concept mapped to active phase or deferred work |
| U5 | Optional isolated proof | Hardware-free static/format proof only | Owner approval; no production backend changes |

U5 is conditional. If no compelling portability case exists, close with a documented defer/reject decision rather than manufacturing implementation scope.

## Recommended architecture posture

### Near term

- Keep the existing PTX and separately validated Volta PTX paths.
- Use llama.cpp as a portable format/quantization/model oracle where its architecture is a match.
- Use Basalt, vLLM and tinygrad to understand scheduling, memory ownership and speculative algorithms.
- Use LiteRT/LiteRT-LM as an independent mobile accelerator reference, not a runtime dependency.
- Keep algorithm prototypes independent and hardware-free until their correctness is established.
- Do not copy the upstream 00-engine directory or mix its NVRM/UEFI runtime into the current libcuda host.

### Medium term

Only when the active owners finish the overlapping phases and the ADR justifies it:
- prototype one algorithmic improvement with an independent CPU/NumPy oracle;
- prove the minimal operator/state contract;
- implement it in the appropriate existing PTX or CPU subsystem with an explicit fallback;
- compare end-to-end quality, latency and throughput;
- use a separate SASS backend only when target-specific performance justifies the extra support burden.

### Long term

After multiple independently validated backends exist, consider:
- a narrow backend-neutral operator contract;
- shared model/artifact metadata with backend-specific capability descriptors;
- automatic source-drift notifications and selective upstream synchronization;
- expanded device packaging and mobile accelerator paths.

No commitment is made to a generic graph compiler, universal tensor framework or drop-in SASS migration.

## Acceptance and exit criteria

- [ ] Exact source pins and ancestry results are reproducible.
- [ ] The analyzer is read-only by default and produces deterministic versioned JSON.
- [ ] Offline fixture tests cover shared and unrelated histories, dirty worktrees, renames, deletes and missing refs.
- [ ] PTX/SASS/device/driver contracts are source-backed.
- [ ] Model/quant/artifact matrix distinguishes parser, conversion, operator, runtime and E2E support.
- [ ] The five reference projects have algorithm and state-machine notes with transfer assessment.
- [ ] A candidate ledger records active-task conflicts and license/provenance.
- [ ] The ADR gives a technically defensible go/no-go decision.
- [ ] Handoff states what must wait for P2/P3/P7/P8 and PR #1/#2/#3.

## Non-goals

No edits to active CPU/GPU runtime sources, PTX kernel source, shared assembly/C operators, model artifacts, server API, Makefile, global CI, global roadmap/task index, P0/P1/P2/P3/P7/P8 task files or current PR heads. No Qwen4, LFM2.5, Engram, DFlash2, LoRA, mobile, multi-GPU or SASS inference implementation.
