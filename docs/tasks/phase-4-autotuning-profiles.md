# P4 — First-run autotuning and persistent profiles

**Phase status:** in progress (P4.1–P4.3 contracts/preflight and P4.4 bounded Qwen3 first-run calibration are complete; broader tuning and runtime policy remain open)
**Prerequisites:** stable, independently benchmarked CPU and supported GPU paths; defined memory/cache controls.  
**Primary output:** safe calibration, bounded tuning, reusable profiles and evidence-backed runtime policy selection.

## Checklist

- [x] **P4.1 — Define hardware fingerprint schema.** Version 1 separates stable hardware identity from OS/kernel, toolchain, backend, peer-access and project-build environment. It records usable CPU ISA/topology, memory/NUMA, each GPU's UUID/PCI identity/CC/VRAM/BAR1, separate device/host/negotiated PCIe evidence, NVLink and directional peer capability. Two canonical SHA-256 IDs allow hardware cache keys to remain stable while software/backend changes invalidate environment-specific profiles. Golden examples preserve the observed Fedora RTX 5060 Ti Gen4 x8 link and the T5500 V100 device-vs-host PCIe capability difference; unknown fields remain explicit. **Met for schema and pinned inventory examples; this does not clear any physical safety gate or validate a runtime backend.** Evidence: [schema and fingerprint rules](../formats/hardware-fingerprint-v1.md), [JSON Schema](../formats/hardware-fingerprint-v1.schema.json), [Fedora example](../history/evidence/2026-12-08-p4-1-hardware-fingerprint-fedora.json), [T5500 example](../history/evidence/2026-12-08-p4-1-hardware-fingerprint-t5500.json), and [deterministic tests](../../scripts/test_hardware_fingerprint.py).
- [x] **P4.2 — Define model fingerprint schema.** Include architecture, model hashes, tensor types, quantization, adapter, table hash/layout, KV/context and tokenizer/template. Unknown fields remain explicit; model artifact identity and runtime-contract identity have separate digests. Goldens cover pinned Qwen4 ISTA IQ3_XXS plus BF16 n-gram and Pi adapter, and Inkling IQ3_S with source-verified tensor histogram and tokenizer/template hashes. **This fingerprints source evidence only; it does not claim llm.asm model support.** Evidence: [schema](../formats/model-fingerprint-v1.schema.json), [rules](../formats/model-fingerprint-v1.md), [Qwen4 manifest](../history/evidence/2026-12-08-p4-2-model-fingerprint-qwen4.json), [Inkling manifest](../history/evidence/2026-12-08-p4-2-model-fingerprint-inkling.json), [tests](../../scripts/test_model_fingerprint.py).
- [x] **P4.3 — Implement capability filtering.** The fail-closed preflight evaluator checks runtime CPU ISA, host RAM, GPU CC/VRAM/UUID, backend driver, model architecture/layers and named physical safety gates before a caller launches a candidate. Missing required observations reject the candidate. It does not yet wrap legacy one-off benchmark commands; new tuning/calibration callers must gate launch on its zero exit status. **Met for the reusable preflight contract and required negative/positive cases; old benchmark scripts are not silently represented as gated.** Evidence: [filter](../../scripts/capability_filter.py), [deterministic tests](../../scripts/test_capability_filter.py), [report](../history/2026-12-08-p4-3-capability-filter.md).
- [x] **P4.4 — Implement short first-run calibration.** Added an offline profile-producing CLI for the existing Qwen3 Q8_0 runtime. It preflights every candidate before execution, verifies model/binary/fingerprint identity, enforces a total time budget, limits GPU execution to one explicitly selected UUID under an exclusive lock, compares generated tokens, and emits a manual profile only from measured candidates. A T5500 run compared CPU at 1/6 threads with three Volta GPU1 repetitions and completed in 43.441/120 seconds; all candidates generated matching tokens. The measured profile selects GPU1 for this model/workload. **The profile is not automatically applied and does not support Qwen4/Inkling.**
  **Evidence:** [implementation and result](../history/2026-12-08-p4-4-first-run-calibration.md), [CLI and tests](../../scripts/first_run_calibration.py), [format/schema](../formats/calibrated-profile-v1.md), [calibration manifest and profile](../history/evidence/2026-12-08-p4-4-first-run-calibration-t5500/final/).
- [ ] **P4.5 — Tune CPU axes independently (partial).** Thread count, affinity, P/E placement, ISA kernel variants and CPU expert workload. The T5500 Qwen3 thread/affinity slice is complete as P4.5a; Fedora coverage and applicable ISA/expert axes remain open. P/E tuning is not applicable to the T5500's homogeneous X5675 CPUs.
  **Evidence:** [P4.5a T5500 report](../history/2026-12-08-p4-5a-t5500-cpu-thread-sweep.md), [raw sweep data](../history/evidence/2026-12-08-p4-5a-t5500-cpu/).
- [x] **P4.5a — Measure T5500 Qwen3 CPU thread count and affinity.** Three-repeat sweep across 1–6 threads, five-repeat finalists at 5/6 threads, and five-repeat pinned/unpinned comparison. The measured candidate is five threads pinned to CPUs 0–5; profile is advisory and applies only to the tested model, binary, workload and hardware fingerprint. **This completes only the T5500 subtask; it does not complete P4.5.** Evidence: [report and raw artifacts](../history/2026-12-08-p4-5a-t5500-cpu-thread-sweep.md).
- [ ] **P4.6 — Tune GPU axes per device.** Device architecture, kernel variants, batch, streams, concurrency, memory occupancy and supported precision.  
  **Evidence:** per-device candidates and quality gates.
- [ ] **P4.7 — Tune memory and lookup policies.** Pinned window, table staging batch, per-GPU hot-row cache and expert residency.  
  **Evidence:** cache/transfer metrics tied to table/model fingerprints.
- [ ] **P4.8 — Keep concurrency dimensions separate.** CPU workers, GPU streams, active sequences and per-GPU engines are separate parameters.  
  **Evidence:** independent measurements and configuration fields.
- [ ] **P4.9 — Implement hierarchical bounded search.** Search only valid combinations, stop on budget/plateau, repeat promising results and retain near-best alternatives.  
  **Evidence:** deterministic search replay and bounded-resource test.
- [ ] **P4.10 — Persist profiles and raw measurements.** Save best/alternate configurations, confidence, hardware/model provenance and raw artifact references.  
  **Evidence:** restart reuses results without full rescan.
- [ ] **P4.11 — Implement selective invalidation.** CPU and GPU results have separate dependencies; model quant, adapter, table, driver and topology changes invalidate only affected tests.  
  **Evidence:** table-driven invalidation tests.
- [ ] **P4.12 — Add runtime safety controls.** Hysteresis, cooldown, in-flight session protection, rollback and last-known-good profile.  
  **Evidence:** fault/oscillation tests and safe rollback.
- [ ] **P4.13 — Maintain multi-objective Pareto frontier.** Quality, aggregate/per-session throughput, TTFT, tail latency, RAM/VRAM, transfer cost and reliability.  
  **Evidence:** profile selection explainability and comparison output.
- [ ] **P4.14 — Add DFlash2 only after compatibility proof.** Tune draft model, draft quant/tokens and acceptance/net throughput independently from target quantization.  
  **Evidence:** compatible model contract, net throughput, quality and memory report.

## References

- [Full autotuning design](../planning/2026-12-03-inkling-cpu-gpu-quant-autotune.md)
- [Benchmark protocol](../benchmarks/README.md)
- [Feature matrix](../FEATURES.md)
