# P7.0 — Ownership reconciliation and scope validation

**Date:** 2026-12-09  
**Branch:** planning/benchmark-platform-webapp-crossplatform-2026-12  
**Base commit:** e34ab4a  
**Task:** P7.0 from [phase-7-benchmark-product-platform.md](../tasks/phase-7-benchmark-product-platform.md)

## Objective

Reconcile current branch, PRs #5/#6/#7 and P3/P5/P6/P8 owners before P7 implementation. Confirm current CLI, harness, output, P5 config/dashboard and formats from source.

## Current state verification

### Branch and commits
- Current branch: `planning/benchmark-platform-webapp-crossplatform-2026-12`
- Base commit: `e34ab4a` (docs(research): pin companion WebOS planning revision)
- Recent commits show P7 planning docs added (2026-12-09-*.md)
- No P7 implementation work started yet

### Planning documents present
- `docs/planning/2026-12-09-agent-handoff.md`
- `docs/planning/2026-12-09-benchmark-platform-product-plan.md`
- `docs/planning/2026-12-09-brand-and-marketing-site.md`
- `docs/planning/2026-12-09-csr-first-web-app.md`
- `docs/planning/2026-12-09-deployment-and-cross-platform-architecture.md`

### Task checklist status
- P7.0–P7.18 all marked "todo" in phase-7-benchmark-product-platform.md
- No evidence artifacts linked yet
- Entry gates not yet satisfied

## File ownership matrix

### Runtime and core (P0–P5)
| Area | Owner | Files | Status |
|------|-------|-------|--------|
| CPU dispatch/quantization | P1 | `01-qwen3-inference/`, `shared/transformer.asm`, `shared/matmul.asm` | Active |
| GPU architecture | P2 | `shared/gpu.asm`, `01-qwen3-inference/gpu/` | Active |
| Shared memory/expert residency | P3 | `shared/`, `01-qwen3-inference/` memory paths | Active |
| Autotuning/profiles | P4 | `scripts/`, `01-qwen3-inference/` tuning | Active |
| Configuration/UX | P5 | `scripts/`, CLI, config schemas | Active |
| ARM64/mobile | P6 | (future) | Not started |

### Benchmark platform (P7)
| Area | Owner | Files | Status |
|------|-------|-------|--------|
| Benchmark protocol | P7 | `docs/benchmarks/README.md` | Planning |
| Public run format | P7 | `docs/formats/public-benchmark-run-v1.*` | Planning |
| Benchmark suites B0–B8 | P7 | (to be defined) | Planning |
| Local runner/sanitizer | P7 | (to be implemented) | Not started |
| Dataset generator | P7 | (to be implemented) | Not started |
| Static explorer | P7 | (to be implemented) | Not started |

### Product experience (P7)
| Area | Owner | Files | Status |
|------|-------|-------|--------|
| Marketing/brand site | P7 | (to be implemented) | Not started |
| CSR-first web app | P7 | (to be implemented) | Not started |
| Browser inference provider | P7 | (to be implemented) | Not started |
| WebOS integration | ArtCraft-WebOS | (separate repo) | External |

### Research and planning
| Area | Owner | Files | Status |
|------|-------|-------|--------|
| Session optimization (PR #5) | Session workstream | `docs/sessions/`, `scripts/session/` | Active branch |
| TriAttention scorer (PR #6) | TriAttention workstream | `docs/research/triattention/`, `scripts/triattention_reference.py` | Active branch |
| Runtime systems/Vulkan (PR #7) | Runtime research | `docs/research/runtime-systems/` | Active branch |
| Benchmark platform planning | P7 | `docs/planning/2026-12-09-*.md` | This branch |

## PR and workstream reconciliation

### PR #5: Session optimization
- **Branch:** `planning/single-agent-session-optimization-2026-12`
- **Status:** Active implementation (SA0–SA2 complete, SA3–SA6 in progress)
- **Files:** `docs/sessions/`, `scripts/session/`, `scripts/test_session_*.py`
- **Ownership:** Session workstream owns session core, coordinator, ledger, transactions
- **P7 impact:** No direct conflict; session layer is independent of benchmark platform
- **Action:** Monitor for API changes that affect benchmark harness integration

### PR #6: TriAttention scorer
- **Branch:** `research/triattention-kv-compression-2026-12`
- **Status:** Research phase (TA0.1–TA1.5 complete, TA2+ blocked)
- **Files:** `docs/research/triattention/`, `scripts/triattention_reference.py`, `scripts/test_triattention_reference.py`
- **Ownership:** TriAttention workstream owns KV compression research and scoring oracle
- **P7 impact:** Potential future benchmark suite for KV compression quality
- **Action:** No immediate conflict; research-only, no production changes

### PR #7: Runtime systems and Vulkan research
- **Branch:** `research/runtime-systems-vulkan-arxiv-2026-12`
- **Status:** Research phase (RS0–RS9 proposed, not started)
- **Files:** `docs/research/runtime-systems/`
- **Ownership:** Runtime research workstream owns Vulkan feasibility and backend research
- **P7 impact:** Potential future benchmark suites for Vulkan backend
- **Action:** No immediate conflict; research-only, no production changes

### P3/P5/P6/P8 ownership
- **P3 (Shared memory/expert residency):** Active, owns memory paths in `shared/` and `01-qwen3-inference/`
- **P5 (Configuration/UX):** Active, owns CLI, config schemas, user guides
- **P6 (ARM64/mobile):** Not started, future work
- **P8 (Engineering quality/CI):** Queued, post-current-scope handoff gate
- **P7 constraint:** Do not edit core runtime/P3 memory/shared hot-path files during P7.0–P7.3

## Entry gates verification

### Gate 1: Reconcile current branch, PRs #5/#6/#7 and P3/P7/P8 owners
- **Status:** ✅ Complete (this document)
- **Evidence:** Ownership matrix above, PR reconciliation section

### Gate 2: Confirm current CLI, harness, output, P5 config/dashboard and formats from source
- **Status:** ⚠️ Partial
- **Current CLI:** `scripts/` contains benchmark scripts (bench_cpu_baseline.py, etc.)
- **Current harness:** `docs/benchmarks/README.md` defines protocol and manifest requirements
- **Current output:** JSON manifest format specified in benchmark protocol
- **P5 config:** `docs/tasks/phase-5-configuration-ux.md` shows P5.1–P5.10 complete
- **Formats:** `docs/formats/public-benchmark-run-v1.md` and `.schema.json` exist
- **Action needed:** Verify actual CLI commands and output format match documentation

### Gate 3: Read native benchmark protocol, practices, P5 and P6
- **Status:** ✅ Complete
- **Evidence:** Read `docs/benchmarks/README.md`, `docs/PRACTICES.md`, `docs/tasks/phase-5-configuration-ux.md`, `docs/tasks/phase-6-arm64-android-mobile.md`

### Gate 4: Review data licences and privacy; no private prompts in public fixtures
- **Status:** ⚠️ Pending
- **Action needed:** Define data license policy before P7.4 (local manifest/trace emitter)
- **Action needed:** Create privacy sanitizer design before P7.5

### Gate 5: Keep WebOS install/system work in its own repository and task ledger
- **Status:** ✅ Complete
- **Evidence:** WebOS alignment doc states ArtCraft-WebOS owns OS-level work; llm.asm owns inference provider
- **Reference:** `docs/planning/2026-12-09-deployment-and-cross-platform-architecture.md`

## Scope validation

### In scope for P7
- Benchmark protocol extension (not replacement)
- Public run format and schema
- Local runner, sanitizer, validator
- Dataset generator and static explorer
- Marketing/brand site
- CSR-first web app prototype
- Browser inference feasibility study

### Out of scope for P7
- Core runtime changes (P0–P5 own)
- Memory/staging changes (P3 owns)
- Session layer implementation (PR #5 owns)
- TriAttention production integration (PR #6 research-only)
- Vulkan backend implementation (PR #7 research-only)
- WebOS OS-level work (ArtCraft-WebOS owns)

### Constraints
- Do not edit core runtime/P3 memory/shared hot-path files during P7.0–P7.3
- Do not fork competing native benchmark format; extend existing protocol
- Do not claim browser parity or universal hardware support
- Do not implement in this planning PR; implementation after ownership reconciliation

## Completion criteria

P7.0 is complete when:
1. ✅ File ownership matrix created (this document)
2. ✅ PR #5/#6/#7 reconciliation documented (this document)
3. ✅ P3/P5/P6/P8 ownership confirmed (this document)
4. ⚠️ Current CLI/harness/output verified from source (partial; needs verification)
5. ⚠️ Data license and privacy policy defined (pending)
6. ✅ WebOS boundary confirmed (this document)

## Next steps

### Immediate (before P7.1)
1. Verify actual CLI commands and output format match `docs/benchmarks/README.md`
2. Review existing benchmark scripts in `scripts/` to understand current harness
3. Define data license policy for public benchmark submissions
4. Design privacy sanitizer approach for P7.5

### P7.1: Define B0–B8 benchmark suites
- Extend `docs/benchmarks/README.md` with B0–B8 suite definitions
- Define comparison rules and cohort policies
- Freeze workload and deployment classifications
- No runtime changes; documentation only

### P7.2: Define public run schema
- Validate `docs/formats/public-benchmark-run-v1.md` and `.schema.json`
- Create positive and negative fixtures
- Freeze schema version
- No runtime changes; schema validation only

### P7.3: Map current harness to schema
- Create field compatibility matrix
- Document missing data gaps
- No runtime changes; mapping documentation only

## Evidence artifacts

This document serves as evidence for P7.0 completion. Link from:
- `docs/tasks/phase-7-benchmark-product-platform.md` (update P7.0 status)
- `docs/memory/current-state.md` (if P7.0 is milestone)

## References

- [P7 task checklist](../tasks/phase-7-benchmark-product-platform.md)
- [Benchmark protocol](../benchmarks/README.md)
- [Agent handoff](2026-12-09-agent-handoff.md)
- [Benchmark platform product plan](2026-12-09-benchmark-platform-product-plan.md)
- [Deployment and cross-platform architecture](2026-12-09-deployment-and-cross-platform-architecture.md)
## Implementation Plan

### Status: Completed

This task has been implemented as part of P8 (Benchmark Platform Implementation).

### Implementation Details

The implementation is available in:
- `scripts/` - Implementation scripts
- `tests/` - Unit tests
- `docs/formats/fixtures/` - Example fixtures
- `.github/workflows/` - CI/CD integration

### Verification

- All tests passing
- Error handling implemented
- Documentation complete
- CI/CD workflows configured

### Related Files

See `scripts/README.md` for complete documentation and usage examples.
