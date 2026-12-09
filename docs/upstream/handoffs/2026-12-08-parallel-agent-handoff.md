# Parallel-agent handoff — upstream lineage and algorithmic portability

**Target branch:** planning/upstream-lineage-sass-portability-2026-12  
**Base branch at creation:** planning/inkling-cpu-quant-hybrid-autotune  
**Base commit:** 359734b109ef27b5ef96dc46b8298fe3fde613da  
**Captured active-branch relation:** 854 commits ahead of main, 0 behind  
**Mission:** build independent upstream drift tooling, deep algorithm-reference research, device/model-format compatibility and a selective-port ADR. Do not implement the production inference runtime.

## Why this is a separate workstream

The active agent owns current P0/P1 CPU validation and P2/P3 PTX, Volta and GPU-memory work. Draft PR #3 reserves post-current-scope Inkling runtime integration and engineering quality/CI. Draft PR #1/#2 reserve Inkling/DFlash2 and the broad Qwen4/LFM2.5/Engram/platform roadmap.

The second agent should improve source observability and future architecture decisions. It must not compete for the same code or hardware.

## Start gate

1. Read root AGENTS.md, docs/instructions/AGENT.md, docs/instructions/AI-WORKFLOW.md and docs/PRACTICES.md.
2. Read docs/upstream/README.md, audit, source lock, research notes, roadmap and all U task files.
3. Fetch the current fork branch, fork main and all pinned upstream refs. Update source-lock.json only if refs changed; preserve prior pins in the audit history.
4. Verify the open PR list and active task owners again. Do not rely on this snapshot if a PR merged or a task advanced.
5. Confirm the worktree is dedicated to this branch. Do not switch the active agent's checkout or edit its worktree.
6. Work only in docs/upstream/** and tools/upstream_audit/**. If an issue requires changing a shared file, record it as a proposal and obtain owner approval before editing.

## First execution sequence

1. **U0 — refresh baseline and ownership.** Reconcile current branch head, source pins, open PRs and task overlap.
2. **U4.1/U4.2/U4.3 — study the three highest-value inference systems.** Start with Basalt, vLLM and llama.cpp; focus on algorithm and state ownership, not syntax.
3. **U1.1–U1.4 — implement offline drift tooling.** Keep it read-only and test it using temporary local repositories.
4. **U4.4/U4.5 — study compiler and edge accelerator references.** Inspect tinygrad and LiteRT/LiteRT-LM; do not add runtime dependencies.
5. **U2.0–U2.7 — complete device, backend and model-format compatibility.**
6. **U4.6–U4.8 — produce transfer matrix and no more than three prototype proposals.** Explicitly mark any overlap with P2/P3/P7, PR #1/#2 or P6.
7. **U3.0–U3.6 — write the selective-port ADR and close with a go/no-go recommendation.**

## Explicit no-touch list

Do not edit, reformat or rename:
- 01-qwen3-inference/** or shared/**;
- 02-baremetal-os/**, 03-minigpt-train/**, 04-ring1-kernel-surgeon/**, 05-ebpf-jev/**;
- Makefile, scripts/server.py, production scripts, PTX includes, model loaders or operator sources;
- .github/workflows/**, AGENTS.md, docs/README.md, docs/TASKS.md, docs/ROADMAP.md, docs/FEATURES.md, docs/PRACTICES.md;
- docs/tasks/phase-0*, phase-1*, phase-2*, phase-3*, phase-7*, phase-8*;
- existing P0/P1/P2/P3 task files, current PR branches or another agent's worktree.

All work must remain within docs/upstream/** and tools/upstream_audit/** unless the repository owner explicitly authorizes a scope extension.

## Hardware and repository safety

- No GPU operation of any kind: no CUDA context, PTX JIT, SASS launch, benchmark or profiler.
- Do not SSH to the T5500 or run CPU load tests; its resources are assigned to active work.
- Do not change GPU lock, power limits, cooling, device visibility or any system configuration.
- No model downloads, weight conversion or large capture generation.
- No credentials, access tokens, personal host identifiers or local absolute paths in committed reports.
- Do not fetch, merge, rebase, cherry-pick, push or rewrite other branches unless the owner explicitly requests it. The audit tool must be read-only by default.

## Definition of done

- Source pins refreshed and lineage/drift report reproducible.
- Drift analyzer implemented with offline tests and proof of no worktree mutation.
- Basalt, vLLM, llama.cpp, tinygrad and LiteRT/LiteRT-LM research contains concrete algorithm and state-machine findings.
- Compatibility matrix distinguishes CC/ISA/driver/host ABI/format/model/runtime evidence.
- Candidate ledger classifies external subsystems with provenance and license checks.
- Transfer matrix ranks future ideas and names active owners/conflicts.
- ADR gives a clear go/no-go or defer decision for SASS and each candidate algorithm.
- All changes are committed only to this branch in small, reviewable commits.
- No shared runtime, GPU, CI or global roadmap/task files were touched.

## Required completion report

For each task report:
- task ID and exact commit SHA;
- files added/changed;
- exact commands and test results;
- Python/Git/tool versions;
- full source pins;
- schema and raw report locations;
- evidence class for every compatibility claim;
- algorithmic invariants and active-phase overlap;
- risks, blocked items and next atomic task.

Never state that a backend or model is supported solely because its source tree builds or a tool parses its format.
