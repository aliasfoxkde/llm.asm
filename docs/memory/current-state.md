# Current project state

**Snapshot date:** 2026-12-04  
**Working branch:** planning/inkling-cpu-quant-hybrid-autotune  
**Purpose:** compact resume context. See linked source documents for detail.

## Repository

- Working repository: [aliasfoxkde/llm.asm](https://github.com/aliasfoxkde/llm.asm).
- Architectural upstream: [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm).
- PTX CUDA source fork: [ryasrk/llm.asm](https://github.com/ryasrk/llm.asm).
- Current lineage passes through the PTX fork. Adding a remote does not alter GitHub fork-parent metadata.
- Keep origin pointed to the user's fork. Pin source SHAs before porting. Do not migrate or rewrite repository history as part of P0.

## Target systems

| Host | User-provided inventory | Constraint |
|---|---|---|
| Fedora | Intel i5-13600K, RTX 5060 Ti 16GB, 32GB RAM | AVX2 CPU and CC12.0 GPU; verify runtime features |
| Dell T5500 | Intel Xeon X5675, 2× V100 16GB, 96GB RAM reported | SSE4.2-safe CPU, CC7.0 Volta; verify physical power/cooling, RAM and PCIe/P2P |
| Android feasibility target | 2025 Moto G Stylus 5G, Snapdragon 6 Gen 3 / SM6475-AB, Adreno 710, 8GB physical + 8GB virtual RAM reported | Feasibility target only; verify exact handset, CPU features, Vulkan, NDK, thermals and accelerator support |

These are user-provided targets until validated on-device/on-host. Virtual memory is not physical model-resident RAM.

## Technical direction

- Treat alesha-pro as architectural upstream and ryasrk as selected PTX source.
- Preserve existing RTX Q8/ternary path.
- Do not assume X5675 supports AVX2 or CC8+ PTX runs on V100.
- CPU may dispatch GPU work using a VRAM-resident expert; GPU performs the math. CPU execution requires host-accessible weights.
- Use canonical host-resident tables where practical, bounded pinned staging and per-GPU caches; benchmark mapped-host reads against batched transfers.
- Distinguish trained PLE/Engram tables, runtime prompt-lookup caches and DFlash2 state.
- Autotuning is staged, bounded, quality-gated, fingerprinted and reversible.
- Future ARM direction: architecture-neutral interfaces, Linux AArch64/NEON CPU backend, then optional Android Vulkan/QNN exploration. Do not make ARM/mobile a P0–P5 prerequisite.
- Phone-server stretch: small local models and lightweight tasks over an authenticated LAN API; explicit service lifecycle, thermal/power controls and physical RAM budget are mandatory.

## Documentation and AI workflow

- Root README is the concise entrypoint; [docs map](../README.md) is the full documentation map.
- [Task index](../TASKS.md), [feature matrix](../FEATURES.md), [agent instructions](../instructions/AGENT.md), [handoff template](../instructions/handoff-template.md) and [AI workflow](../instructions/AI-WORKFLOW.md) are canonical.
- Four repository skills are authored under [.agents/skills](../../.agents/skills/README.md); client discovery/invocation remains unverified (DOC.6–DOC.7).
- Tool candidates are in [tools inventory](../tools/inventory.md); actual availability/versions on target hosts remain unverified (DOC.8–DOC.9).
- DOC.1–DOC.5 done; DOC.6–DOC.12 pending; P0–P5 implementation checklists todo; P6 future/stretch and all tasks todo.

## Immediate next actions

1. P0.1 — Confirm repository state; proceed through [Phase 0](../tasks/phase-0-source-hardware-model-baseline.md).
2. In parallel, complete DOC.6–DOC.7 by checking root instructions and skill discovery in the intended agent client.
3. Do not begin quantization, Volta ports or hybrid scheduling before P0 inventory and baseline gates.
4. Keep P6 deferred unless the core sequence is complete or the user explicitly reprioritizes it.


## Project separation and benchmark provenance

- llm.asm is the project documented here. Its benchmark claims must come from this repository's own controlled runs and artifacts.
- The user separately maintains a llama.cpp fork/project and benchmark session. Those results are external comparative context, not llm.asm measurements.
- Reported separate-project results (2026-12-04): T5500 with 2× V100 16GB ~200 tok/s aggregate; Modal H100 at c8 >1,050 tok/s aggregate; Modal H200 at c8 ~1,340 tok/s aggregate; RTX PRO 6000 worse in that comparison; cloud prefill reported ~29k, exact metric to be clarified.
- Fedora RTX 5060 Ti 16GB approaching the T5500 two-V100 ~200 tok/s is a hypothesis to test, not an established baseline.
- See [cross-project benchmark context](../research/2026-12-04-cross-project-benchmark-context.md). Do not merge these results into [llm.asm historical baselines](../knowledge/baselines.md).
- The roadmap remains actively evolving. MaxInfra is a possible future name only; no rename is approved.
