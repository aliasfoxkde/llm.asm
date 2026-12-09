# P2.2 GPU discovery diagnostics

- **Date:** 2026-12-04
- **Task IDs:** P2.2 complete; P2.3 next but blocked by RTX occupancy; P2.6–P2.13 remain hardware/architecture gated.
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `9b59c0e`
- **End commit:** `c320b2e`
- **Agent/runtime:** Codex; exact runtime build unknown.
- **Skills:** `.agents/skills/hardware-inventory/SKILL.md`, `.agents/skills/task-execution/SKILL.md`, `.agents/skills/docs-maintenance/SKILL.md`; read and applied.
- **Tools:** Python 3, `nvidia-smi`, `lspci`, PCI sysfs, SSH, Git; no CUDA API or kernel execution.
- **Scope:** Add deterministic parsing and static-eligibility tests and collect locked, read-only GPU inventories on Fedora and T5500.

## Findings

- Fedora reports an NVIDIA GeForce RTX 5060 Ti, PCI ID `10de:2d04`, CC 12.0, driver 615.71.09, and 16,311 MiB VRAM. The latest sample had 15,229 MiB used and 100% utilization. It is statically eligible for the current `sm_80` PTX target, but no backend was selected or initialized.
- T5500 reports two Tesla V100-SXM2 16GB devices, PCI ID `10de:1db1`, CC 7.0, driver 580.196.07, each with 16,384 MiB VRAM. Both are statically ineligible for the current `sm_80` PTX module. A separate Volta path and the P0.7 physical gate remain prerequisites for load tests.
- The collector records PCIe capability/current links from sysfs and separately preserves `nvidia-smi` link fields. `lspci` returned no link lines in this environment, so its parsed fields remain null. This exposes the discrepancy rather than merging the sources.
- The exclusive `~/LLM/.gpu.lock` was held for each collection. Collection used only `nvidia-smi`, `lspci` and PCI sysfs; it created no CUDA context and loaded no module or kernel.

## Artifacts and validation

- [Collector](../../scripts/gpu_inventory.py)
- [Deterministic tests](../../scripts/test_gpu_inventory.py)
- [Fedora report](evidence/2026-12-04-fedora-p2-2-gpu-inventory.json)
- [T5500 report](evidence/2026-12-04-t5500-p2-2-gpu-inventory.json)
- `python3 scripts/test_gpu_inventory.py` — 3 tests passed.
- `python3 -m py_compile scripts/gpu_inventory.py scripts/test_gpu_inventory.py` — passed.
- Both target reports parsed as JSON and contained one Fedora device and two T5500 devices; sysfs PCIe values, BAR1, backend candidate and architecture gate were present.
- `make docs-check` and `git diff --check` are run before commit.

## Limitations and next atomic task

This is inventory and static compatibility evidence, not runtime validation or a performance baseline. P2.3 — reproduce RTX baselines under an idle, locked GPU window. P0.10 is currently closed by the observed 100% utilization and approximately 15 GiB allocation. P2.6–P2.13 remain gated as described in the Phase 2 checklist.
