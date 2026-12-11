# P5 — Configuration, CLI and optimization UX

**Phase status:** todo  
**Prerequisites:** P4 schema/profile semantics stable; supported runtime controls implemented.  
**Primary output:** understandable and reversible controls with a CLI-first user experience.

## Checklist

- [ ] **P5.1 — Define versioned configuration schema.** Specify default, type, range, scope (global/device/model/workload), validation and ownership (automatic/manual).  
  **Evidence:** schema, examples and migration tests.
- [ ] **P5.2 — Implement config read/validate/dump CLI.** Display detected capabilities, selected profile, unsupported options and reasons.  
  **Evidence:** CLI tests and stable machine-readable output.
- [ ] **P5.3 — Implement Automatic mode.** Use only validated capabilities and profiles; expose why a decision was selected.  
  **Evidence:** deterministic replay from saved measurements.
- [ ] **P5.4 — Implement Optimal mode.** Select the best measured balanced Pareto profile for the selected workload and constraints.  
  **Evidence:** comparison against recorded candidates.
- [ ] **P5.5 — Implement Custom mode.** Expose objective weights for speed, intelligence/quality, concurrency and latency without equating them to one quantization level.  
  **Evidence:** mapping tests and readable explanation.
- [ ] **P5.6 — Implement Expert mode.** Expose only supported manual controls for CPU ISA/threads/affinity, per-GPU batch, quantization, KV, DFlash2, table cache and expert placement.  
  **Evidence:** invalid options are rejected safely; overrides can be reset.
- [ ] **P5.7 — Add workload profiles.** Interactive coding, batch, long context, reasoning/research and general chat.  
  **Evidence:** profiles derive from benchmark data and have explicit trade-offs.
- [ ] **P5.8 — Add profile export/import.** Include fingerprints, measurements, version and provenance; revalidate on import.  
  **Evidence:** portability and mismatch tests.
- [ ] **P5.9 — Add dashboard only after CLI schema stabilizes.** Display active devices, CPU/GPU split, throughput, latency, memory, table/expert hit rates and tuning history.  
  **Evidence:** UI uses actual runtime telemetry; no mock metrics presented as live.
- [ ] **P5.10 — Update user documentation and support matrix.** Explain Automatic/Optimal/Custom/Expert semantics and per-device compatibility.  
  **Acceptance:** all controls are documented, reversible and limited to validated capabilities.

## References

- [Full configuration plan](../planning/2026-12-03-inkling-cpu-gpu-quant-autotune.md)
- [Feature matrix](../FEATURES.md)
- [Benchmark protocol](../benchmarks/README.md)
