# Agent handoff — benchmark platform, website and cross-platform planning

**Repository:** https://github.com/aliasfoxkde/llm.asm  
**Branch:** planning/benchmark-platform-webapp-crossplatform-2026-12  
**Plan:** [P7 overview](2026-12-09-benchmark-platform-product-plan.md)  
**Tasks:** [P7.0–P7.18](../tasks/phase-7-benchmark-product-platform.md)

## First action

Read the P7 plan, research and source lock, existing benchmark protocol, PRACTICES.md and canonical AGENT instructions. Perform P7.0 before coding.

### Ownership

- P0–P5 runtime work remains critical path; P6 owns ARM64/mobile.
- Reconcile PR #5 session, #6 TriAttention scorer, #7 runtime research and active P3/P7/P8 work.
- Inspect actual current source; record exact SHAs, file owners and capability status.
- Do not edit core runtime/P3 memory/shared hot-path files during P7.0–P7.3.

### Benchmark before website

Define B0–B8, cohort rules, metric formulas, data licenses and versioned schema before UI. Extend docs/benchmarks/README.md; do not fork a competing native format. Include quality, failure and useful-agent-result measures. Preserve speculative stream-event semantics.

### Safe evidence pipeline

Local runner emits versioned record and raw trace. Sanitizer previews every field and redacts identifiers, paths, tokens, prompts and responses by default. Start with artifact-only GitHub PRs. CI runs trusted base-branch validation against data only; never execute contributor code/packages. Protocol-valid is not reproduced. Human review for unusual results.

### Deployment principles

Native / Direct Host Performance is primary llm.asm performance lane on a general host OS; maintain portable native. Compare container/VM with matched same-host workload; no universal speed claim. Installed WebOS is a distinct OS-level future product owned by ArtCraft-WebOS, not a current llm.asm feature.

### CSR boundaries

UI runs client-side; browser inference is separate WASM/WebGPU provider. UI works without browser inference or backend. Native pairing explicit; no localhost scanning, management API exposure or hidden remote fallback.

### WebOS alignment

ArtCraft-WebOS owns bootable OS, ISO/install, kernel/distro/driver choice, system service manager, desktop shell and system management. llm.asm supplies a local user-space inference provider. A WebOS machine must run local models without separate remote inference server. Integrate via versioned capability/service contract, not source copying or coupled release schedules.

### Execution discipline

Follow P7 tasks and canonical repo rules. One logical commit/PR per task where practical. Record files, SHA, commands, tests, outputs, limitations and next task. No speedup, backend, browser parity or OS capability inferred from papers/plans alone.
