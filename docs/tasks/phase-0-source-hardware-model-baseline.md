# P0 — Source, hardware, model and baseline inventory

**Phase status:** todo  
**Purpose:** establish what code, hardware, model artifacts and test baselines actually exist before implementation begins.  
**Depends on:** none.  
**Primary output:** a reproducible P0 inventory report under `docs/history/` or a dated `docs/knowledge/` record, linked below.

## Checklist

- [ ] **P0.1 — Confirm repository state.** Record `git status`, current branch, HEAD SHA, origin URL, tracked/untracked work and local modifications. Do not reset or clean unknown work.  
  **Evidence:** initial repository snapshot in the P0 report.
- [ ] **P0.2 — Pin source remotes.** Keep origin on `aliasfoxkde/llm.asm`; add/fix `upstream` = `alesha-pro/llm.asm` and `ptx` = `ryasrk/llm.asm`; fetch tags and record HEAD SHAs without merging.  
  **Evidence:** `git remote -v`, remote HEAD SHAs, tags and branch list.
- [ ] **P0.3 — Map source ancestry and divergence.** Compare current fork with pinned upstream and PTX source; classify files/components as upstream-derived, PTX-specific, locally modified or conflicting.  
  **Evidence:** source lineage table with commit links and proposed selective-port list.
- [ ] **P0.4 — Capture Fedora CPU inventory.** Record CPU model/stepping, P/E core topology, runtime ISA flags, online/allowed CPUs, NUMA, kernel, compiler, NASM/binutils and memory.  
  **Evidence:** machine-readable hardware manifest and raw discovery output.
- [ ] **P0.5 — Capture Fedora GPU/platform inventory.** Record RTX PCI IDs, CC, VRAM, driver, PCIe link, BAR1, clocks/thermals, power limit and CUDA Driver API availability.  
  **Evidence:** machine-readable GPU/platform manifest.
- [ ] **P0.6 — Capture T5500 CPU/RAM/OS inventory.** Record X5675 stepping/ISA, socket/core topology, BIOS/OS RAM and DIMMs, NUMA, storage, kernel and toolchain.  
  **Evidence:** hardware manifest; explicitly reconcile the reported 96GB with observed values.
- [ ] **P0.7 — Validate T5500 physical GPU safety.** Identify exact V100 SKU/form factor, board power, slot/link width, auxiliary power, PSU, cables, cooling, airflow and chassis fit. Do not stress the cards until this passes.  
  **Evidence:** photographs/part identifiers or vendor documentation where available, measured inventory, pass/block decision and user-facing blocker where unresolved.
- [ ] **P0.8 — Capture T5500 GPU topology without load testing.** Record both GPU IDs, PCIe negotiated speed/width, BAR1, driver visibility, CC, peer capability and NVLink status.  
  **Evidence:** per-device manifest and topology output; do not infer P2P/NVLink from V100 branding.
- [ ] **P0.9 — Build current CPU baseline on Fedora.** Build the unchanged CPU target and record compiler/build flags and binary hash.  
  **Evidence:** clean build log and artifact hash.
- [ ] **P0.10 — Build and smoke-test current RTX path.** Run existing supported build/tests on the 5060 Ti under the project's GPU lock and thermal rules.  
  **Evidence:** test summary, model identity, driver, command and benchmark baseline.
- [ ] **P0.11 — Establish existing regression baseline.** Run current PTX, architecture, regression and server tests before edits; record failures without silently fixing unrelated issues.  
  **Evidence:** dated test report with raw logs and known failures.
- [ ] **P0.12 — Pin model artifacts.** Select exact Inkling model, Pi adapter, tokenizer/template and candidate GGUFs; record repository revisions, release IDs, file hashes and licenses.  
  **Evidence:** immutable model manifest; do not commit model weights.
- [ ] **P0.13 — Inventory model tensors.** Extract tensor names, shapes, dimensions, offsets, byte sizes, alignments and GGUF type IDs; cross-check with an independent reader.  
  **Evidence:** machine-readable tensor inventory and mismatch report.
- [ ] **P0.14 — Verify architecture and routing.** Confirm parameter counts, expert counts/top-k, shared experts, routing semantics, recurrent/loop passes, activation/state contracts and context limits from exact config/source.  
  **Evidence:** model architecture note with citations to exact metadata/source revisions.
- [ ] **P0.15 — Inventory Pi adapter.** Record tensor names/shapes, target modules, rank/scaling, precision requirements and compatibility with the base model.  
  **Evidence:** adapter manifest and loadability conclusion.
- [ ] **P0.16 — Inventory n-gram/PLE/Engram assets.** Determine whether the selected checkpoint has trained lookup tables, runtime prompt-lookup only, or both; record shape, dtype, row count, hash/index function, access distribution and file size.  
  **Evidence:** table inventory or explicit not-present finding; distinguish from DFlash2 state.
- [ ] **P0.17 — Verify normal Linux execution separately.** Document the standard Linux user-process build/run flow; verify that bare-metal boot is not a prerequisite for CPU/GPU development.  
  **Evidence:** reproducible commands and platform dependencies.
- [ ] **P0.18 — Publish P0 decision report.** Summarize confirmed facts, assumptions, unsupported paths, physical blockers, test baselines and implementation sequence. Link all evidence from the task index and history.  
  **Acceptance:** all preceding items are done or explicitly blocked with reason and unblock condition; no unknown is silently represented as supported.

## Required report structure

1. Repository lineage and pinned SHAs.
2. Fedora manifest.
3. T5500 manifest and physical safety decision.
4. Existing build/test baseline.
5. Model, GGUF, adapter and table inventory.
6. Supported/unsupported/blocked capability matrix.
7. Risks, decisions and next actionable tasks.

## References

- [Hardware and source architecture](../research/2026-12-03-heterogeneous-memory-residency.md)
- [CPU/GPU research](../research/2026-12-03-cpu-quant-hybrid.md)
- [Detailed implementation plan](../planning/2026-12-03-inkling-cpu-gpu-quant-autotune.md)
- [Benchmark protocol](../benchmarks/README.md)
- [Agent workflow](../instructions/AI-WORKFLOW.md)
