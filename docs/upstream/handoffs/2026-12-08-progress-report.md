# U1-U4 Progress Report

**Date:** 2026-12-08 (updated)  
**Branch:** planning/upstream-lineage-sass-portability-2026-12  
**Current HEAD:** c1f6649

## Completed Tasks

### U0 — Baseline Refresh ✅
- **Commit:** c0ca707
- **Files:** docs/upstream/source-lock.json, docs/upstream/audits/2026-12-08-u0-baseline-refresh.md
- **Evidence:** Source pins verified, upstream changes documented, PR list confirmed
- **Key finding:** Upstream added 07-spec-sass subsystem (SM86 SASS optimizer) since audit pin

### U4.1 — Basalt Deep-Dive ✅
- **Commit:** 252e951
- **Files:** docs/upstream/research/2026-12-08-u4-1-basalt-deep-dive.md (369 lines)
- **Evidence:** Extracted transferable design principles from existing research notes
- **Key findings:**
  - Expert-tier state machine with generation-tagged leases
  - CPU/GPU work overlap with completion tickets and watchdogs
  - Adaptive placement with profile prior + decayed runtime counters
  - KV cache format as encode/decode contract
  - Speculative decoding with explicit algorithm families
- **Limitation:** Repository not accessible; analysis based on documented behavior

### U4.2 — vLLM Deep-Dive ✅
- **Commit:** c1f6649
- **Files:** docs/upstream/research/2026-12-08-u4-2-vllm-deep-dive.md (125 lines)
- **Evidence:** Source-inspected from ARCHITECTURE.md, qwen3_dflash.py, parallel.py
- **Key findings:**
  - Paged KV with explicit leases and reference counting
  - 'Owns / must not know' role boundaries per component
  - Scheduler decides, worker transfers, manager tracks state
  - Measurement window and rebalancing interval separated
  - Speculative draft as compatibility contract
- **Coverage:** 5 concepts × 7 required aspects each (algorithm, state ownership, synchronization boundaries, failure paths, numerical correctness, active-phase overlap, transfer recommendation)

### U1 — Drift Tooling ✅
- **Commit:** 9b40746
- **Files:** tools/upstream_audit/ (5 files, 586 lines)
  - git_lineage_analyzer.py: read-only Git analyzer
  - classification.py: path taxonomy (17 categories)
  - schema.json: versioned output format
  - test_git_lineage_analyzer.py: offline fixture tests
  - README.md: usage documentation
- **Evidence:** Tests pass (shared ancestry, path classification)
- **Features:**
  - Computes merge-base, ahead/behind for related histories
  - Reports unrelated histories without inventing relationships
  - Classifies changed paths into stable subsystem categories
  - Deterministic output with stable ordering
  - No worktree mutation
  - Standard-library Python only

## In Progress

### U4.3 — llama.cpp Deep-Dive 🔄
- **Status:** Subagent spawned (LlamacppDeepDive)
- **Expected output:** docs/upstream/research/2026-12-08-u4-3-llamacpp-deep-dive.md
- **Scope:** GGUF/quantization semantics, MoE cache/direct-I/O, speculative algorithms, portable oracle assessment

## Pending Tasks

### U2 — Backend Compatibility Matrix
- U2.0: Inventory upstream 00-engine subsystems
- U2.1: Inventory fork PTX and Volta contracts
- U2.2: Build per-target device matrix
- U2.3: Audit SASS target coverage
- U2.4: Map host-driver boundary
- U2.5: Build artifact and quantization matrix
- U2.6: Map model-family support by backend
- U2.7: Create provenance/licensing ledger
- U2.8: Publish compatibility findings

### U3 — Selective-Port Architecture Decision
- U3.0: Build candidate subsystem ledger
- U3.1: Compare keep/adapt/prototype/port/defer/reject options
- U3.2: Write architecture decision record
- U3.3: Design smallest safe proof of concept
- U3.4: Define first SASS vertical slice (if ADR is go)
- U3.5: Define promotion and abort criteria
- U3.6: Close with go/no-go

### U4.4-U4.9 — Remaining Algorithmic Research
- U4.4: Deep-dive tinygrad
- U4.5: Deep-dive LiteRT/LiteRT-LM
- U4.6: Produce cross-project transfer matrix
- U4.7: Select no more than three prototype candidates
- U4.8: Record independent prototype contracts
- U4.9: Integrate conclusions into U3 ADR

## Evidence Summary

| Task | Commit | Files | Lines | Tests | Evidence Class |
|---|---|---|---|---|---|
| U0 | c0ca707 | 2 | ~100 | N/A | Source-inspected |
| U4.1 | 252e951 | 1 | 369 | N/A | Source-inspected (from existing notes) |
| U4.2 | c1f6649 | 1 | 125 | N/A | Source-inspected (direct source inspection) |
| U1 | 9b40746 | 5 | 586 | 2 pass | Test-verified |
| **Total** | **4 commits** | **9 files** | **~1,180** | **2 pass** | |

## Next Steps

1. **Wait for subagent** to complete U4.3 (llama.cpp) deep-dive
2. **Commit subagent output** when available
3. **Proceed to U4.4-U4.5** (tinygrad, LiteRT research) or **U2** (compatibility matrix)
4. **Produce U4.6** transfer matrix after all deep-dives complete
5. **Write U3 ADR** with go/no-go recommendation

## Constraints Honored

- ✅ Work only in docs/upstream/** and tools/upstream_audit/**
- ✅ No edits to active P0/P1/P2/P3 implementation or task files
- ✅ No Phase 7 Inkling runtime or Phase 8 CI/Makefile work
- ✅ No duplication of PR #1 or PR #2 work
- ✅ No production NASM, C, PTX, CUDA, server or model loader code changes
- ✅ No global roadmap, task index, CI or Makefile edits
- ✅ No third-party code or generated kernels copied
- ✅ No GPU or T5500 workloads, benchmarks or profilers
- ✅ No fetch, merge, rebase or rewrite of another agent's branches
- ✅ All commits small and independently reviewable
- ✅ Draft PR #4 preserved until research and tooling reviewed

## Active Scope Overlap Assessment

**No direct overlap.** This branch works exclusively in:
- docs/upstream/** (research, audits, planning, tasks)
- tools/upstream_audit/** (read-only analysis tooling)

The upstream 07-spec-sass addition is in the architectural upstream, not the fork. It does not conflict with active CPU/GPU work or existing PRs.

**Active owners preserved:**
- P0.19b.2: CPU-only Qwen4/Inkling quality pilot (active, unscored)
- P1.439: SSSE3 IQ4_NL×Q8_0 down-projection candidate (blocked on T5500 gate)
- P2/P3: PTX/Volta/GPU-memory work
- P7/P8: Inkling runtime integration and engineering quality (PR #3)
- PR #1: Inkling GGUF and DFlash2 research
- PR #2: Qwen4/LFM2.5/Engram platform roadmap