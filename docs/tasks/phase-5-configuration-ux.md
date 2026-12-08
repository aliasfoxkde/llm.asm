# P5 — Configuration, CLI and optimization UX

**Phase status:** in progress (P5.1/P5.2 and P5.3a complete; P5.3b/c Qwen3 target application checks complete; remaining Automatic-mode work and modes remain open)
**Prerequisites:** P4 schema/profile semantics stable; supported runtime controls implemented.  
**Primary output:** understandable and reversible controls with a CLI-first user experience.

## Checklist

- [x] **P5.1 — Define versioned configuration schema.** V1 specifies types, defaults, ranges, global/device/model/workload scopes, manual ownership, and capability revalidation for controls already exposed by the Qwen3 `.asmbin` CLI. CPU and historically validated Qwen3 Volta examples are included. A strict migration helper maps only known CLI flags and requires a verified model hash; unsupported flags are rejected. **This is a contract/helper only; no config-loading CLI or new model/backend support is implied.** Evidence: [schema](../formats/runtime-config-v1.schema.json), [contract](../formats/runtime-config-v1.md), [CPU example](../history/evidence/2026-12-08-p5-1-runtime-config-cpu.json), [Volta example](../history/evidence/2026-12-08-p5-1-runtime-config-volta.json), [migration helper](../../scripts/migrate_runtime_config.py), [tests](../../scripts/test_runtime_config.py).
- [x] **P5.2 — Implement offline config read/validate/dump CLI.** Display detected capabilities, selected profile, unsupported options and reasons. Validation checks fingerprint digests, the configured local model-file SHA-256, backend evidence, device capabilities, CUDA visibility and explicitly supplied physical gates. It does not probe live hardware, load a model, or apply configuration to an inference runtime; `selected_profile` remains null.
  **Evidence:** [implementation report](../history/2026-12-08-p5-2-runtime-config-cli.md), [CLI](../../scripts/runtime_config_cli.py), [tests](../../scripts/test_runtime_config_cli.py), [Qwen3 model fingerprint](../history/evidence/2026-12-08-p5-2-model-fingerprint-qwen3.json).
- [ ] **P5.3 — Implement Automatic mode.** Use only validated capabilities and profiles; expose why a decision was selected.  
  - [x] **P5.3a — Add offline deterministic profile recommendation.** Combine only calibration captures with matching hardware/model/workload identity; recompute candidate summaries; reject stale binaries, failed parity, unsafe capabilities and CPU captures requiring unrepresentable affinity; rank eligible candidates by geometric mean of median prefill/decode throughput. Emit a suggested config without applying it.
    **Evidence:** [report](../history/2026-12-08-p5-3a-automatic-profile-recommendation.md), [GPU1 output](../history/evidence/2026-12-08-p5-3a-t5500-recommendation/gpu-recommendation.json), [CPU fallback output](../history/evidence/2026-12-08-p5-3a-t5500-recommendation/cpu-recommendation.json), [tests](../../scripts/test_runtime_config_cli.py).
  - [x] **P5.3b — Apply a recommendation through the supported Qwen3 runtime.** `scripts/runtime_config_runner.py` verifies recommendation/profile/calibration digests, candidate identity, model/runtime binary hashes, and capability/physical-gate eligibility. Default behavior is a JSON launch plan; `--execute` adds live CPU or UUID-pinned GPU checks, validates GPU driver/idle state/configured limit, takes the exclusive GPU lock, sets child visibility, and launches with argv (no shell). Deterministic tests cover planning, tamper rejection, live GPU checks and mocked process execution. **Complete for the tested profile:** T5500 Qwen3 CPU inference completed through `--execute` with output parity and exit 0; raw result, resource timing and before/after GPU snapshots are recorded. See [P5.3b/c report](../history/2026-12-08-p5-3b-runtime-application.md).
    **Evidence:** [runner](../../scripts/runtime_config_runner.py), [tests](../../scripts/test_runtime_config_runner.py), and [work record](../history/2026-12-08-ai-work-p5-3b-runtime-application.md).
  - [x] **P5.3c — Validate recommended-profile GPU application on bounded GPU1.** The recorded Volta recommendation completed through `--execute`, pinned to the exact GPU1 UUID under the exclusive lock and unchanged 150 W configured limit. Output/exit status, dmon, before/after snapshots and process lists confirm GPU0 isolation and GPU1 cleanup. This does not clear P0.7 physical qualification or authorize stress/dual-GPU testing. Evidence: [P5.3b/c report](../history/2026-12-08-p5-3b-runtime-application.md).
  **P5.3 remains partial:** P5.3b/c demonstrate target runtime application for the tested Qwen3 profiles, but the full live Automatic-mode workflow is not implemented. Recommendations still depend on caller-supplied snapshots and physical-gate attestations.
- [x] **P5.4 — Implement Optimal mode.** `runtime_config_cli.py optimal` replays identity, determinism, parity, capability and physical-gate checks; applies explicit backend/thread constraints; removes candidates dominated on median prefill and decode throughput; and selects the balanced geometric-mean winner with deterministic ties. It is offline and never applies settings. **Evidence:** [report](../history/2026-12-08-p5-4-optimal-profile.md), [GPU-enabled replay](../history/evidence/2026-12-08-p5-4-optimal-profile/optimal-gpu.json), [CPU-constrained replay](../history/evidence/2026-12-08-p5-4-optimal-profile/optimal-cpu.json), [contract](../formats/optimal-recommendation-v1.md), [schema](../formats/optimal-recommendation-v1.schema.json), and CLI tests.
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
