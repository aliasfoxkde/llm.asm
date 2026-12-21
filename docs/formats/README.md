# Format specifications

- [Public benchmark run v1](public-benchmark-run-v1.md) — proposed public benchmark record semantics, cohort policy, metric definitions and trust levels; JSON Schema in [public-benchmark-run-v1.schema.json](public-benchmark-run-v1.schema.json).

Versioned format and sidecar contracts live here. Proposals are explicitly labeled and do not imply runtime support.

- [Hardware fingerprint v1](hardware-fingerprint-v1.md) — stable hardware and execution-environment cache-key schema with Fedora/T5500 golden samples; checked by `scripts/test_hardware_fingerprint.py`.
- [Expert mode v1](expert-mode-v1.md) — allowlisted config edits, validation and reset behavior.
- [Custom recommendation v1](custom-recommendation-v1.md) — objective preferences with explicit measurement availability.
- [Optimal recommendation v1](optimal-recommendation-v1.md) — provenance-checked Pareto selection from measured profiles.
- [Automatic runtime workflow v1](automatic-runtime-v1.md) — final result summary for the bounded calibrate/recommend/apply command.
- [Model fingerprint v1](model-fingerprint-v1.md) — model artifact and runtime-contract cache keys with Qwen4/Inkling goldens; checked by `scripts/test_model_fingerprint.py`.
- [Model manifest v1](model-manifest-v1.md) — immutable model identity: artifact hash, quantization, tokenizer/template hashes and versions, tensor descriptors; checked by `scripts/test_model_manifest_schema.py`.
- [Cache/state ownership v1](cache-state-ownership-v1.md) — state component ownership, lifecycle, session isolation and failure modes (P1-05 design).
- [Backend dispatch/fallback v1](backend-dispatch-fallback-v1.md) — exact capability check, explicit fallback, no silent reinterpretation (P1-06 design).
- [Artifact compatibility v1](artifact-compatibility-v1.md) — manifest/capability/tensor/tokenizer/quant validation chain (P1-07 design).
- [Runtime configuration v1](runtime-config-v1.md) — versioned contract for currently exposed Qwen3 runtime controls; schema and CLI migration tests are in `scripts/test_runtime_config.py`.
- [Runtime profile bundle v1](runtime-profile-bundle-v1.md) — fingerprint-bound capture export/import with replay validation and no automatic application.
- [Bounded-search artifact v1](bounded-search-artifact-v1.md) — immutable search results, measured candidate summaries and raw logs with provenance-bound verification and restart reuse; checked by `scripts/test_bounded_search_artifacts.py`.
- [Bounded-search dependencies v1](bounded-search-dependencies-v1.md) — per-test dependency snapshots and selective invalidation rules; checked by `scripts/test_bounded_search_invalidation.py`.
- [Runtime profile safety v1](runtime-profile-safety-v1.md) — deterministic hysteresis, cooldown, in-flight session protection and last-known-good rollback policy; checked by `scripts/test_runtime_profile_safety.py`.
- [Multi-metric Pareto profiles v1](pareto-profile-comparison-v1.md) — explicit quality/throughput/latency/memory/transfer/reliability frontier and weighted comparison; checked by `scripts/test_pareto_profiles.py`.
- [First-run calibration and measured profile v1](calibrated-profile-v1.md) — bounded, capability-gated Qwen3 probes and a manual, fingerprint-bound output profile; regression tests are in `scripts/test_first_run_calibration.py`.
- [Inkling metadata sidecar v1](inkling-sidecar-v1.md) — non-executable source metadata map; separate from `.asmbin`.
- [Validation run v1](validation-run-v1.schema.json) — schema-valid manifest for deterministic validation runs (command, commit, model/source hashes, host, toolchain, limits, artifacts, status); common runner in `scripts/run_validation.py`, checked by `scripts/test_run_validation.py`.
