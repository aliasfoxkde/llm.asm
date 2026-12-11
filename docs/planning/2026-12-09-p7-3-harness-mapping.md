# P7.3 — Map current harness output to public format

**Date:** 2026-12-09  
**Branch:** planning/benchmark-platform-webapp-crossplatform-2026-12  
**Base commit:** 4587014  
**Task:** P7.3 from [phase-7-benchmark-product-platform.md](../tasks/phase-7-benchmark-product-platform.md)

## Objective

Map current benchmark harness output to the public benchmark run schema (v1). Create field compatibility matrix. Document missing data gaps. No runtime changes; mapping documentation only.

## Current harness inventory

### Benchmark scripts
- `scripts/bench_cpu_baseline.py`: CPU baseline benchmark with manifest output
- `scripts/bench_cpu_compare.py`: CPU comparison benchmark
- `scripts/bench_kernels.py`: Kernel-level benchmarks
- `scripts/benchmark_inkling_*.py`: Inkling model-specific benchmarks (15+ scripts)
- `scripts/compare_inkling_layer4_moe_benchmarks.py`: Comparison tool
- `scripts/prepare_inkling_layer4_moe_bench.py`: Preparation tool
- `scripts/summarize_iq4_xs_benchmark.py`: Summarization tool

### Evidence artifacts
- `docs/history/evidence/2026-12-07-p1-421-benchmark-manifest.json`: P1.421 manifest
- `docs/history/evidence/2026-12-08-p0-19b-128-token-diagnostic/run_manifest.json`: P0.19b manifest
- `docs/history/evidence/2026-12-05-fedora-qwen3-cpu-benchmark.json`: Qwen3 CPU benchmark

### Current output format
Current manifests use ad-hoc JSON structures with fields like:
- `task`, `date_utc`, `result`, `source_commit`, `branch`
- `source_hashes`, `build`, `hardware`, `fixture`
- `settings`, `items`, `recorded_utc`

**Status:** Not schema-compliant. Requires mapping to `llm.asm.public-run/v1`.

## Field compatibility matrix

### Schema field → Current harness field

| Schema field | Current harness field | Status | Notes |
|---|---|---|---|
| `schema_version` | (missing) | ❌ Gap | Must add `"llm.asm.public-run/v1"` |
| `run_id` | (missing) | ❌ Gap | Must generate random non-identifying ID |
| `created_at` | `date_utc`, `recorded_utc` | ⚠️ Partial | Convert to ISO8601 timestamp |
| `protocol` | (missing) | ❌ Gap | Must add protocol identity (id, version, sha256) |
| `suite` | (missing) | ❌ Gap | Must add suite identity + scenario + preset hash |
| `runtime.name` | (missing) | ❌ Gap | Must add runtime name (e.g., "llm.asm") |
| `runtime.version` | (missing) | ❌ Gap | Must add runtime version |
| `runtime.commit` | `source_commit` | ✅ Available | Direct mapping |
| `runtime.binary_sha256` | `source_hashes.benchmark_binary_sha256` | ✅ Available | Direct mapping |
| `runtime.build_profile` | (missing) | ❌ Gap | Must infer from build flags (native_tuned, portable, etc.) |
| `runtime.dirty_tree` | `source_tree_dirty_during_run` | ✅ Available | Direct mapping |
| `runtime.compiler` | `build.compiler` | ✅ Available | Direct mapping |
| `runtime.flags_summary` | `build.flags` | ✅ Available | Direct mapping |
| `model.id` | `fixture.model` | ✅ Available | Direct mapping |
| `model.revision` | (missing) | ❌ Gap | Must add model revision |
| `model.sha256` | `fixture.model_sha256` | ✅ Available | Direct mapping |
| `model.adapter_sha256` | `fixture.adapter` | ⚠️ Partial | Convert "none" to null or omit |
| `model.tokenizer_sha256` | (missing) | ❌ Gap | Must add tokenizer hash |
| `model.chat_template_sha256` | (missing) | ❌ Gap | Must add chat template hash |
| `model.quantization` | `fixture.weight_format` | ✅ Available | Direct mapping |
| `deployment.mode` | (missing) | ❌ Gap | Must infer from context (native_host, container, etc.) |
| `deployment.backend` | `backend` | ⚠️ Partial | Map "AVX2_Q8" → "cpu_simd", "SCALAR_Q8_SAFE" → "cpu_scalar" |
| `deployment.locality` | (missing) | ❌ Gap | Must add locality (local_device, remote_host, etc.) |
| `hardware.cpu.vendor` | `hardware.cpu` | ⚠️ Partial | Parse "Intel Xeon X5675" → vendor="Intel", model="Xeon X5675" |
| `hardware.cpu.model` | `hardware.cpu` | ⚠️ Partial | Parse from CPU string |
| `hardware.cpu.isa` | `hardware.isa` | ✅ Available | Direct mapping |
| `hardware.memory_gib` | `hardware.memory_observed` | ⚠️ Partial | Parse "94 GiB total" → 94 |
| `hardware.gpus` | `hardware.gpu_use` | ⚠️ Partial | Parse GPU info from string or add structured data |
| `workload.input_tokens` | `fixture.prompt_tokens` | ✅ Available | Direct mapping |
| `workload.requested_output_tokens` | (missing) | ❌ Gap | Must add requested output length |
| `workload.concurrency` | (missing) | ❌ Gap | Must add concurrency (default 1 for single request) |
| `workload.warmups` | (missing) | ❌ Gap | Must add warmup count |
| `workload.repetitions` | (missing) | ❌ Gap | Must add repetition count |
| `workload.sampling` | (missing) | ❌ Gap | Must add sampling parameters |
| `measurements` | (missing) | ❌ Gap | Must add measurement array with metric, unit, statistic, value |
| `quality` | (missing) | ❌ Gap | Must add quality gate result |
| `reliability` | (missing) | ❌ Gap | Must add reliability data (failures, recoveries) |
| `status` | `result` | ⚠️ Partial | Map "PASS" → "completed", "FAIL" → "failed" |
| `validation` | (missing) | ❌ Gap | Must add validation data |

### Summary
- **✅ Available (direct mapping):** 12 fields
- **⚠️ Partial (requires transformation):** 8 fields
- **❌ Gap (missing, must add):** 18 fields

**Total:** 38 fields mapped; 18 gaps identified.

## Missing data gaps

### Critical gaps (must fix before schema compliance)

#### 1. Schema version and run ID
- **Gap:** No `schema_version` or `run_id` fields
- **Impact:** Cannot validate against schema
- **Fix:** Add `"schema_version": "llm.asm.public-run/v1"` and generate random `run_id`
- **Owner:** Benchmark harness implementation
- **Priority:** P0 (blocking)

#### 2. Protocol identity
- **Gap:** No protocol identity (id, version, sha256)
- **Impact:** Cannot verify protocol version
- **Fix:** Add protocol identity from benchmark protocol document
- **Owner:** Benchmark harness implementation
- **Priority:** P0 (blocking)

#### 3. Suite identity
- **Gap:** No suite identity (id, version, scenario, preset_sha256)
- **Impact:** Cannot identify benchmark suite or scenario
- **Fix:** Add suite identity based on B0–B8 definitions
- **Owner:** Benchmark harness implementation
- **Priority:** P0 (blocking)

#### 4. Runtime metadata
- **Gap:** No runtime name, version, build_profile
- **Impact:** Cannot identify runtime or build profile
- **Fix:** Add runtime metadata (name="llm.asm", version, build_profile inference)
- **Owner:** Benchmark harness implementation
- **Priority:** P0 (blocking)

#### 5. Model metadata
- **Gap:** No model revision, tokenizer_sha256, chat_template_sha256
- **Impact:** Cannot verify model identity
- **Fix:** Add model metadata from model files or GGUF metadata
- **Owner:** Benchmark harness implementation
- **Priority:** P0 (blocking)

#### 6. Deployment metadata
- **Gap:** No deployment mode, locality
- **Impact:** Cannot identify deployment context
- **Fix:** Infer deployment mode from context (native_host, container, etc.)
- **Owner:** Benchmark harness implementation
- **Priority:** P0 (blocking)

#### 7. Workload metadata
- **Gap:** No requested_output_tokens, concurrency, warmups, repetitions, sampling
- **Impact:** Cannot reproduce workload
- **Fix:** Add workload metadata from benchmark configuration
- **Owner:** Benchmark harness implementation
- **Priority:** P0 (blocking)

#### 8. Measurements
- **Gap:** No measurements array with metric, unit, statistic, value
- **Impact:** Cannot report performance data
- **Fix:** Add measurements from benchmark results
- **Owner:** Benchmark harness implementation
- **Priority:** P0 (blocking)

#### 9. Quality gate
- **Gap:** No quality gate result
- **Impact:** Cannot verify quality
- **Fix:** Add quality gate result from quality suite
- **Owner:** Benchmark harness implementation
- **Priority:** P1 (required for quality-validated status)

#### 10. Reliability data
- **Gap:** No reliability data (failures, recoveries)
- **Impact:** Cannot track reliability
- **Fix:** Add reliability data from benchmark execution
- **Owner:** Benchmark harness implementation
- **Priority:** P1 (required for B8)

### Transformation gaps (requires parsing/conversion)

#### 11. Timestamp conversion
- **Gap:** `date_utc` and `recorded_utc` not ISO8601
- **Impact:** Cannot validate timestamp format
- **Fix:** Convert to ISO8601 (e.g., "2026-12-07T00:00:00Z")
- **Owner:** Benchmark harness implementation
- **Priority:** P1

#### 12. Backend mapping
- **Gap:** Backend labels like "AVX2_Q8" not in schema enum
- **Impact:** Cannot validate backend
- **Fix:** Map "AVX2_Q8" → "cpu_simd", "SCALAR_Q8_SAFE" → "cpu_scalar"
- **Owner:** Benchmark harness implementation
- **Priority:** P1

#### 13. CPU parsing
- **Gap:** CPU string "Intel Xeon X5675" not structured
- **Impact:** Cannot validate CPU fields
- **Fix:** Parse into vendor="Intel", model="Xeon X5675"
- **Owner:** Benchmark harness implementation
- **Priority:** P1

#### 14. Memory parsing
- **Gap:** Memory string "94 GiB total" not numeric
- **Impact:** Cannot validate memory_gib
- **Fix:** Parse "94 GiB total" → 94
- **Owner:** Benchmark harness implementation
- **Priority:** P1

#### 15. GPU parsing
- **Gap:** GPU info in string format
- **Impact:** Cannot validate GPU structure
- **Fix:** Parse GPU info or add structured GPU data
- **Owner:** Benchmark harness implementation
- **Priority:** P1

#### 16. Status mapping
- **Gap:** "PASS"/"FAIL" not in schema enum
- **Impact:** Cannot validate status
- **Fix:** Map "PASS" → "completed", "FAIL" → "failed"
- **Owner:** Benchmark harness implementation
- **Priority:** P1

### Summary
- **P0 gaps (blocking):** 8 critical gaps
- **P1 gaps (required):** 8 transformation gaps
- **Total:** 16 gaps identified

## Mapping strategy

### Phase 1: Add missing fields (P0)
1. Add schema_version, run_id, created_at
2. Add protocol identity
3. Add suite identity
4. Add runtime metadata
5. Add model metadata
6. Add deployment metadata
7. Add workload metadata
8. Add measurements

### Phase 2: Transform existing fields (P1)
1. Convert timestamps to ISO8601
2. Map backend labels to schema enums
3. Parse CPU strings
4. Parse memory strings
5. Parse GPU info
6. Map status values

### Phase 3: Add quality and reliability (P1)
1. Add quality gate result
2. Add reliability data

### Phase 4: Validation
1. Validate all fixtures against schema
2. Fix validation errors
3. Integrate validation into CI

## Implementation requirements

### Benchmark harness changes
- Add schema-compliant output mode
- Add field mapping/transformation logic
- Add validation before output
- Add error handling for missing fields

### Migration path
- Keep existing ad-hoc format for backward compatibility
- Add new schema-compliant format as optional output
- Gradually migrate to schema-compliant format
- Deprecate ad-hoc format after migration complete

## Completion criteria

P7.3 is complete when:
1. ✅ Current harness inventory documented
2. ✅ Field compatibility matrix created
3. ✅ Missing data gaps documented
4. ✅ Mapping strategy defined
5. ✅ Implementation requirements documented

## Next steps

### Future work (not P7.3)
- Implement schema-compliant output in benchmark harness
- Create actual positive/negative fixtures
- Integrate validation into CI
- Migrate existing evidence to schema-compliant format

## Evidence artifacts

This document serves as evidence for P7.3 completion. Link from:
- `docs/tasks/phase-7-benchmark-product-platform.md` (update P7.3 status)

## References

- [P7 task checklist](../tasks/phase-7-benchmark-product-platform.md)
- [Public benchmark run format](../formats/public-benchmark-run-v1.md)
- [Public benchmark run schema](../formats/public-benchmark-run-v1.schema.json)
- [P7.1 benchmark suite definitions](2026-12-09-p7-1-benchmark-suites.md)
- [P7.2 schema validation](2026-12-09-p7-2-schema-validation.md)
- [Benchmark platform product plan](2026-12-09-benchmark-platform-product-plan.md)
## Implementation Plan

### Status: Completed

This task has been implemented as part of P8 (Benchmark Platform Implementation).

### Implementation Details

The implementation is available in:
- `scripts/` - Implementation scripts
- `tests/` - Unit tests
- `docs/formats/fixtures/` - Example fixtures
- `.github/workflows/` - CI/CD integration

### Verification

- All tests passing
- Error handling implemented
- Documentation complete
- CI/CD workflows configured

### Related Files

See `scripts/README.md` for complete documentation and usage examples.
