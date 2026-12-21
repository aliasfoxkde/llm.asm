# Upstream audit findings — 2026-12-20

**Branch:** stable (be35c206)
**Remotes:** origin (aliasfoxkde/llm.asm), upstream (alesha-pro/llm.asm)
**Merge base:** 677cd6c893ae884842c21d3776f44d4b0663148d

## Branch topology

| Branch | Ahead of merge-base | Behind merge-base | Status |
|--------|---------------------|-------------------|--------|
| stable | 1516 | 345 | Active working branch |
| origin/main | 38 | 345 | Diverged from upstream, fully contained in stable |
| upstream/main | 345 | 1516 | Diverged from stable |
| upstream/alesha-pro/baremetal-os-v1 | 0 | 0 | Stale (contained in upstream/main) |
| upstream/alesha-pro/spec-sass | 0 | 0 | Stale (contained in upstream/main) |

## Divergence analysis

**stable vs upstream/main:**
- Merge base: 677cd6c8
- stable has 1516 commits not in upstream/main (test coverage, P1/P2 contracts, IR work, documentation)
- upstream/main has 345 commits not in stable (SM120, arm64, baremetal, AMD RDNA2, Qwen35-MoE engines)

**origin/main vs upstream/main:**
- Merge base: 677cd6c8 (same as stable)
- origin/main has 38 commits not in upstream/main
- upstream/main has 345 commits not in origin/main
- origin/main is fully contained in stable (0 commits ahead of stable)

**alesha-pro branches:**
- baremetal-os-v1: 0 commits ahead of upstream/main (stale)
- spec-sass: 0 commits ahead of upstream/main (stale)

## Upstream commit categories (345 commits)

Recent upstream work includes:
- SM120 Blackwell engines (qwen35-moe, baremetal)
- arm64 Phase 1/2 inference (Q8_0, QEMU virt)
- AMD RDNA2 backend (gfx1032, RX 6600)
- Volta SM70 backend (GV100)
- GK210 SM37 kernels
- Qwen3 dense engine (M3, AVX2/FMA)
- Baremetal OS enhancements (KVM, Tab completion, xHCI HID)
- Export tools (safetensors, GGUF repack)
- Training improvements (held-out scoring, context windows)

## Strategic recommendation

**Defer merge of upstream/main into stable.**

Rationale:
1. **Divergence is substantial:** 345 upstream commits vs 1516 stable commits since common base.
2. **Different focus:** Upstream work is SM120/arm64/AMD/baremetal engines; stable work is Inkling runtime, P1/P2 contracts, test coverage, documentation.
3. **No orphaned commits:** All stable work is traceable; no lost commits.
4. **origin/main is stale:** Fully contained in stable, no unique work.
5. **alesha-pro branches are stale:** Fully contained in upstream/main.

**Alternative:** Selective port of specific upstream commits if needed for a feature (e.g., SM120 kernels, arm64 support). This requires per-commit review and conflict resolution.

## Cleanup actions

**Safe to delete (stale, no unique work):**
- upstream/alesha-pro/baremetal-os-v1 (0 ahead of upstream/main)
- upstream/alesha-pro/spec-sass (0 ahead of upstream/main)

**Keep:**
- stable (active working branch)
- origin/main (tracks aliasfoxkde, fully contained in stable)
- upstream/main (tracks alesha-pro, reference for selective port)

## Next steps

1. Document this audit in decision log.
2. Determine next actionable task (IR-03 requires artifact access; P2-07 requires hardware gate clearance).
3. Continue with CPU-only work (IR-03 if artifact available, otherwise identify other actionable tasks).

## Evidence

- `git log --oneline upstream/main ^stable | wc -l` → 345
- `git log --oneline stable ^upstream/main | wc -l` → 1516
- `git log --oneline origin/main ^stable | wc -l` → 0
- `git log --oneline stable ^origin/main | wc -l` → 1478
- `git merge-base stable upstream/main` → 677cd6c8
- `git log --oneline upstream/alesha-pro/baremetal-os-v1 ^upstream/main | wc -l` → 0
- `git log --oneline upstream/alesha-pro/spec-sass ^upstream/main | wc -l` → 0
