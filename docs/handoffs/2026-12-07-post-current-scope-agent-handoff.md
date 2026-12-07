# Agent handoff — post-current-scope runtime integration and quality

**Target branch:** `planning/post-p1-runtime-integration-quality-2026-12`  
**Parent implementation branch at creation:** `planning/inkling-cpu-quant-hybrid-autotune`  
**Parent commit at creation:** `8584fd350f6d92b305b9d4aa35b49388cf77e347`  
**Status:** queued follow-on work; do not start until the entry gate passes.

## Start gate — mandatory

This handoff is intentionally queued behind the currently active agent scope. It is not permission to interrupt or replace that work.

Before implementing anything:

1. Fetch the latest implementation branch and compare it with this branch's parent. Rebase/merge the latest completed work into the handoff branch using a normal, reviewable history; never force-push.
2. Read root `AGENTS.md`, `docs/instructions/AGENT.md`, `docs/instructions/AI-WORKFLOW.md`, `docs/PRACTICES.md`, current `docs/TASKS.md`, and both Phase 7/8 task files.
3. Read the latest Phase 1 checklist and memory. At this planning snapshot P1.435 is open, but that number is not a fixed promise: the active scope may have advanced or expanded.
4. Confirm the owner-authorized Phase 1 scope is complete or explicitly checkpointed, all active tasks have a final status, and the last run's exact commit/evidence are recorded. Completion of P1.435 alone is not sufficient if the active scope has moved on.
5. Reconfirm model and upstream source revisions, artifact hashes, capture fixtures and reference command availability. Never depend on unpinned local scratch files.
6. Recheck host/device state. Do not launch GPU work unless relevant GPU lock, idle, thermal and physical-safety gates pass. The recorded RTX occupancy and T5500/V100 power concern remain reasons to default to CPU-only work.

If any gate fails, do not begin P7 implementation. Record the concrete blocker and wait for the authorized checkpoint; continue only independent documentation/test-inventory work if the project owner has authorized it.

## First execution sequence

1. **P8.1 — reconcile the live handoff snapshot.** Bring task index, roadmap and memory into agreement with the active Phase 1 checklist and latest commit.
2. **P8.2 — inventory the build and test surface.** Categorize all Make targets and scripts, identify the deterministic hardware-free CPU regression subset and record device-affecting operations.
3. **P8.3/P8.4 — make regression repeatable.** Build the bounded CPU test target and wire it into PR CI. Keep GPU and long-running quality/performance jobs outside the default hosted lane.
4. **P7.1–P7.5 — agree the minimal runtime boundary.** Pin source graph semantics, catalog/tensor ownership, workspace and execution plan before wiring operators.
5. **P7.6 onward — integrate one connected model runtime.** Replace capture-fed intermediates with values produced by the project runtime. Extend layer and recurrent behavior, prompt handling and decode in small tasks.
6. **P7.12–P7.16 — prove the product path.** Require end-to-end correctness, quality and performance manifests before updating support claims.
7. **P8.7 onward — refactor and harden incrementally.** Do not combine a sweeping Makefile rewrite, runtime implementation and kernel optimization in one change.

The authoritative acceptance criteria are in [Phase 7](../tasks/phase-7-inkling-runtime-integration.md) and [Phase 8](../tasks/phase-8-engineering-quality-ci.md). The strategic rationale is in the [follow-on plan](../planning/2026-12-07-post-current-scope-runtime-integration-and-quality-plan.md).

## Non-goals and hard constraints

- Do not interrupt, rewrite or silently supersede active Phase 1 work.
- Do not port Qwen4, LFM2.5 or another architecture as part of the first Inkling runtime slice.
- Do not start Engram, DFlash2, LoRA runtime, multi-GPU, host-table residency, autotuning, dashboard or Android work until explicit prerequisites pass.
- Do not claim full inference from captures, operator oracles, graph plans or layer-local validation.
- Do not optimize kernels based only on microbenchmark improvements; require end-to-end parity and measured workload benefit.
- Do not use captured logits, outputs or recurrent state as runtime inputs in the final supported path.
- Do not commit model weights, large generated captures, scratch binaries, secrets or unpinned third-party source.
- Preserve the Qwen3 inference path and all existing tested behavior.
- Keep CPU baseline code safe for the X5675; optional ISA paths must be independently detected and dispatched.
- Preserve the GPU lock and all documented physical/thermal restrictions.

## Required agent completion report

At the end of each atomic task, report:

- task ID and exact commit;
- changed files and design decision;
- exact commands, test tiers and results;
- host/CPU ISA and model/source hashes where relevant;
- numerical limits and observed maxima;
- raw artifact/manifest paths;
- what remains unsupported, blocked or unmeasured;
- next atomic task.

Never report a task complete based solely on a code change or successful compile. Update the phase checklist, task index, roadmap, memory and work history according to repository workflow.
