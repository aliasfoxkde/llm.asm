# Current project state

**Snapshot date:** 2026-12-03  
**Working branch:** planning/inkling-cpu-quant-hybrid-autotune  
**Purpose:** compact resume context. See the linked source document for detail.

## Repository

- Working repository: [aliasfoxkde/llm.asm](https://github.com/aliasfoxkde/llm.asm).
- Architectural upstream: [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm).
- PTX CUDA source fork: [ryasrk/llm.asm](https://github.com/ryasrk/llm.asm).
- Current code lineage passes through the PTX fork. Adding an upstream remote does not alter GitHub fork-parent metadata.
- Keep origin pointed to the user's fork. Pin all source SHAs before porting. Do not migrate or rewrite repository history as part of P0.

## Target systems

| Host | User-provided inventory | Important implementation constraint |
|---|---|---|
| Fedora | Intel i5-13600K, RTX 5060 Ti 16GB, 32GB RAM | AVX2 CPU path and CC12.0 GPU baseline; verify runtime features |
| Dell T5500 | Intel Xeon X5675, 2× V100 16GB, 96GB RAM reported | SSE4.2-safe CPU path and CC7.0 Volta GPU path; verify physical power/cooling, RAM and PCIe/P2P topology |

Hardware details above are user-provided targets until validated with the [hardware-inventory skill](../../.agents/skills/hardware-inventory/SKILL.md) and recorded as runtime observations.

## Technical direction

- Treat alesha-pro as architectural upstream and ryasrk as selected PTX implementation source.
- Preserve the existing RTX Q8/ternary path.
- Do not assume X5675 supports AVX2 or that existing CC8+ PTX kernels run on V100.
- CPU can dispatch a kernel that uses a GPU-resident expert without a host copy; GPU executes the math. CPU expert execution requires host-accessible weights.
- Use one canonical host-resident table where practical, bounded pinned staging and per-GPU caches; benchmark mapped-host reads against batched transfers.
- Distinguish trained PLE/Engram tables, runtime prompt-lookup n-gram caching and DFlash2 state.
- Autotuning is staged, bounded, quality-gated, fingerprinted and reversible.

## Current documentation state

- P0–P5 atomic task checklists are under [docs/tasks/](../tasks/README.md).
- [docs/TASKS.md](../TASKS.md) is the task index; [docs/ROADMAP.md](../ROADMAP.md) is strategic summary.
- Canonical long-form instructions live in [docs/instructions/AGENT.md](../instructions/AGENT.md).
- Repo skills live under [.agents/skills/](../../.agents/skills/README.md); tools are catalogued in [docs/tools/](../tools/README.md).
- Feature support states are in [docs/FEATURES.md](../FEATURES.md).

## Immediate next action

Start **P0.1 — Confirm repository state** and then proceed sequentially through [Phase 0](../tasks/phase-0-source-hardware-model-baseline.md). Do not begin quantization, Volta ports or hybrid scheduling until P0 inventory and baseline gates are complete.
