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

## Documentation and AI workflow

- Root README is a concise user entrypoint; [docs/README.md](../README.md) is the full documentation map.
- [docs/TASKS.md](../TASKS.md) indexes phase-specific atomic tasks under [docs/tasks/](../tasks/README.md).
- [docs/FEATURES.md](../FEATURES.md) tracks user-visible support status.
- Canonical long-form agent instructions live in [docs/instructions/AGENT.md](../instructions/AGENT.md); concise prompts use [handoff-template.md](../instructions/handoff-template.md).
- AI activity/evidence policy is [AI-WORKFLOW.md](../instructions/AI-WORKFLOW.md); work records live in [history/](../history/README.md).
- Four repository skills are authored under [.agents/skills/](../../.agents/skills/README.md); discovery/invocation in the selected agent client remains unverified (DOC.6–DOC.7).
- Tool candidates are listed in [docs/tools/inventory.md](../tools/inventory.md); availability and versions on both target hosts remain unverified (DOC.8–DOC.9).
- Current task state: DOC.1–DOC.5 done; DOC.6–DOC.12 pending; P0–P5 implementation checklists are todo.

## Immediate next actions

1. **P0.1 — Confirm repository state** and proceed through [Phase 0](../tasks/phase-0-source-hardware-model-baseline.md).
2. In parallel, complete **DOC.6–DOC.7** by checking root instruction and repo skill discovery in the actual coding-agent client.
3. Do not begin quantization, Volta ports or hybrid scheduling until P0 inventory and baseline gates are complete.
