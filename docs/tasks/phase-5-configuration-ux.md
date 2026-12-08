# P5 — Configuration, CLI and optimization UX

**Phase status:** in progress (P5.1 schema/migration helper and P5.2 offline read/validate/dump CLI complete; runtime config application and modes remain open)
**Prerequisites:** P4 schema/profile semantics stable; supported runtime controls implemented.  
**Primary output:** understandable and reversible controls with a CLI-first user experience.

## Checklist

- [x] **P5.1 — Define versioned configuration schema.** V1 specifies types, defaults, ranges, global/device/model/workload scopes, manual ownership, and capability revalidation for controls already exposed by the Qwen3 `.asmbin` CLI. CPU and historically validated Qwen3 Volta examples are included. A strict migration helper maps only known CLI flags and requires a verified model hash; unsupported flags are rejected. **This is a contract/helper only; no config-loading CLI or new model/backend support is implied.** Evidence: [schema](../formats/runtime-config-v1.schema.json), [contract](../formats/runtime-config-v1.md), [CPU example](../history/evidence/2026-12-08-p5-1-runtime-config-cpu.json), [Volta example](../history/evidence/2026-12-08-p5-1-runtime-config-volta.json), [migration helper](../../scripts/migrate_runtime_config.py), [tests](../../scripts/test_runtime_config.py).
- [x] **P5.2 — Implement offline config read/validate/dump CLI.** Display detected capabilities, selected profile, unsupported options and reasons. Validation checks fingerprint digests, the configured local model-file SHA-256, backend evidence, device capabilities, CUDA visibility and explicitly supplied physical gates. It does not probe live hardware, load a model, or apply configuration to an inference runtime; `selected_profile` remains null.
  **Evidence:** [implementation report](../history/2026-12-08-p5-2-runtime-config-cli.md), [CLI](../../scripts/runtime_config_cli.py), [tests](../../scripts/test_runtime_config_cli.py), [Qwen3 model fingerprint](../history/evidence/2026-12-08-p5-2-model-fingerprint-qwen3.json).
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
