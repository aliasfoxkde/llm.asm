# U0 — Baseline refresh and ownership reconciliation

**Date:** 2026-12-08T18:30:00Z  
**Branch:** planning/upstream-lineage-sass-portability-2026-12  
**Commit:** 5b4b32f  
**Merge base with active branch:** 359734b109ef27b5ef96dc46b8298fe3fde613da

## Source pin refresh

| Repository | Role | Previous pin | Current pin | Change |
|---|---|---|---|---|
| alesha-pro/llm.asm | Architectural upstream | 4329d9dd | b9088e1 | +3 commits: added 07-spec-sass subsystem |
| ryasrk/llm.asm | Immediate PTX lineage | 21722c5 | 21722c5 | Unchanged |
| aliasfoxkde/llm.asm main | Fork default | 21722c5 | 21722c5 | Unchanged |
| aliasfoxkde/llm.asm active | Active implementation | 359734b | d18f9a2 | +2 commits: Qwen4 GPU1 smoke records |

## Upstream changes since audit

The architectural upstream added a new `07-spec-sass` subsystem between the audit pin (4329d9dd) and the current head (b9088e1):

- **124b646:** Add 07-spec-sass: live self-optimizing SM86 SASS + 4/82-SM 1/64 judge + Mind-Git rollback
- **a651c67:** feat(spec-sass): upgrade to Dual-GPU (GPU 0+1), Qwen3-8B Q4_K, active-prefix Mind-Git (<4 ms) & cross-card ABBA/BAAB
- **b9088e1:** docs(spec-sass): clean up README and internal comments for public release

**Scope:** 14 files changed, 6,378 insertions. New subsystem for SM86 (Ampere) SASS binary optimization using:
- Direct ELF .cubin parsing and mutation
- Potts/Ising surrogate model with 2,048-replica parallel tempering MCMC
- Hardware-isolated 4/82-SM judge via cuGreenCtxCreate
- Active-prefix Mind-Git KV-cache rollback (<4 ms)
- Dual-GPU execution on RTX 3090 (SM86)

**Relevance:** This is a separate SASS optimization system targeting SM86, not the SM120/Blackwell path documented in 00-engine. It demonstrates live binary mutation with hardware verification but uses a different architecture and execution model than the fork's PTX backend.

## Open pull requests

| PR | Head branch | Base | Scope |
|---|---|---|---|
| #1 | planning/inkling-dflash2-rtx5060ti | main | Inkling GGUF and DFlash2 research/plan |
| #2 | planning/qwen4-lfm25-engram-platform-2026-12 | main | Qwen4, LFM2.5, Engram, VIVERE, speculation and platform roadmap |
| #3 | planning/post-p1-runtime-integration-quality-2026-12 | planning/inkling-cpu-quant-hybrid-autotune | Post-current-scope Inkling runtime integration and engineering quality |
| #4 | planning/upstream-lineage-sass-portability-2026-12 | main | Upstream algorithm research and backend portability workstream (this branch) |

## Active task ownership

The active implementation branch (planning/inkling-cpu-quant-hybrid-autotune) owns:
- P0.19b.2: CPU-only Qwen4/Inkling quality pilot (active, unscored)
- P1.439: SSSE3 IQ4_NL×Q8_0 down-projection candidate (blocked on T5500 gate)
- P2/P3: PTX/Volta/GPU-memory work
- P7/P8: Inkling runtime integration and engineering quality (queued in PR #3)

PR #1 and #2 own:
- Inkling/DFlash2 speculative decoding research
- Qwen4/LFM2.5/Engram platform roadmap

This research branch (PR #4) owns:
- U0: Source pin refresh and ownership reconciliation (this report)
- U1: Read-only Git drift analyzer
- U2: Device/backend/format compatibility matrix
- U3: Selective-port architecture decision record
- U4: Algorithmic systems research (Basalt, vLLM, llama.cpp, tinygrad, LiteRT)

## Overlap assessment

**No direct file or task overlap.** This branch works exclusively in:
- docs/upstream/**
- tools/upstream_audit/** (to be created)

The upstream 07-spec-sass addition is a new subsystem in the architectural upstream, not in the fork. It does not conflict with the fork's PTX backend or active CPU/GPU work.

## Next actions

1. Complete U4.1–U4.3: deep-dive Basalt, vLLM and llama.cpp algorithmic references
2. Implement U1.1–U1.4: read-only Git drift analyzer with offline tests
3. Complete U2: device/backend/format compatibility matrix
4. Produce U3: selective-port architecture decision record

## Evidence

- Source pins verified via `git rev-parse` on all remotes
- Upstream diff inspected via `git log` and `git diff --stat`
- PR list verified via GitHub API
- Branch ancestry verified via `git merge-base`
- All commands executed read-only; no worktree mutation