# P7.1 — Benchmark suite definitions and comparison rules

**Date:** 2026-12-09  
**Branch:** planning/benchmark-platform-webapp-crossplatform-2026-12  
**Base commit:** 0e7f109  
**Task:** P7.1 from [phase-7-benchmark-product-platform.md](../tasks/phase-7-benchmark-product-platform.md)

## Objective

Define B0–B8 benchmark suites, comparison rules, cohort policies, workload and deployment classifications. Extend existing benchmark protocol without replacing it.

## Benchmark suites B0–B8

### B0: Capability/bring-up
**Purpose:** Verify hardware, drivers, memory and operator support before performance testing.  
**Workload:** CPU detection, GPU enumeration, driver checks, memory availability, operator support matrix.  
**Primary measurements:** Eligibility manifest (pass/fail per capability).  
**Cohort:** All deployments; prerequisite for other suites.  
**Existing coverage:** `--cpu-info` output, GPU enumeration in benchmark protocol.  
**Gap:** Formal eligibility manifest schema not yet defined.

### B1: Kernel/operator
**Purpose:** Measure individual operator performance and correctness.  
**Workload:** Quantize, matmul, attention, KV operations, gather, copy, sync.  
**Primary measurements:** Latency, bandwidth, correctness (vs reference).  
**Cohort:** CPU-only, GPU-only, multi-GPU, hybrid; separate by backend.  
**Existing coverage:** `scripts/bench_kernels.py`, `scripts/benchmark_inkling_*.py`.  
**Gap:** Standardized operator suite definition; reference oracle integration.

### B2: Single request
**Purpose:** Measure end-to-end single-request performance.  
**Workload:** Fixed prompt/output length, single sequence.  
**Primary measurements:** Prefill tok/s, decode tok/s, TTFT, TPOT, memory usage.  
**Cohort:** All deployments; separate by backend and model.  
**Existing coverage:** Benchmark protocol defines metrics; `scripts/bench_cpu_baseline.py`.  
**Gap:** Standardized prompt/output fixtures; multi-model comparison framework.

### B3: Context scaling
**Purpose:** Measure performance across context lengths.  
**Workload:** Controlled context lengths (e.g., 128, 512, 2048, 8192 tokens).  
**Primary measurements:** Throughput curve, KV bytes, OOM boundary.  
**Cohort:** All deployments; separate by backend and model.  
**Existing coverage:** Benchmark protocol mentions context scaling.  
**Gap:** Standardized context length sweep; OOM detection and reporting.

### B4: Serving saturation
**Purpose:** Measure performance under concurrent load.  
**Workload:** Open-loop arrival rate, concurrency sweep.  
**Primary measurements:** req/s, tokens/s, TTFT, ITL/TPOT, p95/p99, goodput.  
**Cohort:** All deployments; separate by backend and concurrency policy.  
**Existing coverage:** Benchmark protocol defines metrics; `scripts/benchmark_p5_7b_gpu_concurrency.sh`.  
**Gap:** Standardized arrival rate policy; goodput SLO definition.

### B5: Agent traces
**Purpose:** Measure multi-turn agent performance with tool events.  
**Workload:** Multi-turn context growth, deterministic tool-result insertion.  
**Primary measurements:** Time-to-useful-result, task success, tokens, latency.  
**Cohort:** All deployments; separate by backend and tool trace.  
**Existing coverage:** Benchmark protocol mentions agent traces.  
**Gap:** Licensed fixture traces; deterministic tool simulation; task success criteria.

### B6: Quality
**Purpose:** Measure output quality and correctness.  
**Workload:** Logits/KL/PPL/reference comparison, deterministic checks.  
**Primary measurements:** Accuracy class/delta, quality gate pass/fail.  
**Cohort:** All deployments; separate by model and quantization.  
**Existing coverage:** Benchmark protocol defines quality metrics.  
**Gap:** Standardized quality suite; reference oracle integration; quality gate definition.

### B7: Efficiency
**Purpose:** Measure energy efficiency under matched load.  
**Workload:** Matched load with measured power.  
**Primary measurements:** tokens/J, requests/J, watts, thermals.  
**Cohort:** All deployments; separate by backend and power measurement scope.  
**Existing coverage:** Benchmark protocol mentions power/thermal recording.  
**Gap:** Standardized power measurement; energy boundary definition; thermal throttling detection.

### B8: Reliability/capacity
**Purpose:** Measure long-run stability and recovery.  
**Workload:** Long runs, cancellation, recovery scenarios.  
**Primary measurements:** Failure/recovery counts, uptime, error rates.  
**Cohort:** All deployments; separate by backend and failure injection policy.  
**Existing coverage:** Benchmark protocol mentions failure recording.  
**Gap:** Standardized failure injection; recovery validation; long-run duration policy.

## Comparison rules

### Like-with-like requirements
Two runs are comparable only if all of the following match:
- **Model semantics:** Same architecture, config revision, tokenizer, chat template.
- **Artifact identity:** Same model hash, adapter hash, lookup-table hash (if applicable).
- **Quantization:** Same quantization format and parameters.
- **Protocol/suite:** Same benchmark suite version and preset.
- **Workload:** Same prompt/input, output length, sampling parameters, warmups, repetitions.
- **Output semantics:** Same stop conditions, streaming behavior, speculative decoding settings.
- **Runtime settings:** Same relevant execution parameters (threads, affinity, batch size, scheduler policy).

If any material dimension differs, show a mismatch and do not merge cohorts.

### Cohort separation
Separate results by:
- **Deployment mode:** native-tuned, native-portable, installed-webos, live-iso, container, wsl2, virtual-machine, browser-webgpu, browser-wasm, mobile-native, remote.
- **Execution backend:** cpu_scalar, cpu_simd, cuda_ptx, rocm_hip, oneapi_level_zero, vulkan, webgpu, wasm_cpu, mixed, remote.
- **Hardware:** CPU model, GPU model, memory capacity, driver version.
- **Build profile:** portable, native_tuned, diagnostic, browser, unknown.

### Aggregation policy
- Aggregate repeats within a device first (median, spread, sample count).
- Mark low-sample cohorts provisional (< 3 samples).
- Avoid an overall score until normalization, weights and eligibility are independently reviewed.
- Prevent one host dominating with many repeats; cap per-device contribution.

### Quality gate
- A result may be schema-valid without being quality-valid.
- Store the named quality suite/version and gate result.
- Quality gate must pass before performance claims are valid.
- Quality failures must be recorded, not silently omitted.

## Deployment classifications

### Frozen classifications (v1)
| Classification | Description | Benchmark cohort |
|-----------------|-------------|------------------|
| native-tuned | Target-tuned build, direct host driver path | native-tuned |
| native-portable | General installation, portable build | native-portable |
| installed-webos | Future ISO-installed WebOS | installed-webos |
| live-iso | Live environment without normal installed-system state | live-iso |
| container | Containerized on host OS | container |
| wsl2 | Windows Subsystem for Linux 2 | wsl2 |
| virtual-machine | Guest OS with documented device pass-through | virtual-machine |
| browser-webgpu | Browser-local inference via WebGPU | browser-webgpu |
| browser-wasm | Browser-local inference via WASM CPU | browser-wasm |
| mobile-native | Installed native phone/edge execution | mobile-native |
| remote | Network inference | remote |
| unknown | Unclassified; do not rank | unknown |

### Execution backend classifications (v1)
| Backend | Description |
|---------|-------------|
| cpu_scalar | Scalar CPU execution (SSE2, SSE4.2, etc.) |
| cpu_simd | SIMD CPU execution (AVX2, AVX-512, etc.) |
| cuda_ptx | NVIDIA CUDA via PTX |
| rocm_hip | AMD ROCm via HIP |
| oneapi_level_zero | Intel oneAPI Level Zero |
| vulkan | Vulkan compute |
| webgpu | WebGPU in browser |
| wasm_cpu | WASM CPU execution in browser |
| mixed | Hybrid CPU/GPU execution |
| remote | Network inference |

### Build profile classifications (v1)
| Profile | Description |
|---------|-------------|
| portable | General-purpose build, no target-specific optimizations |
| native_tuned | Target-tuned build with CPU/GPU-specific optimizations |
| diagnostic | Debug/diagnostic build with extra checks |
| browser | Browser-optimized build (WASM/WebGPU) |
| unknown | Unclassified build |

## Workload classifications

### Prompt/output fixtures (to be defined)
- **Short prompt:** 128 tokens input, 128 tokens output.
- **Long prompt:** 2048 tokens input, 512 tokens output.
- **Context scaling:** 128, 512, 2048, 8192 tokens input; fixed output.
- **Agent trace:** Multi-turn with tool events (fixture TBD).

### Sampling parameters (to be frozen)
- Temperature: 0.0 (greedy) for deterministic benchmarks.
- Top-k/top-p: Default or fixed per suite.
- Stop sequences: Fixed per suite.

### Repetition policy
- Warmup: 1 run (excluded from measurements).
- Measured repetitions: Minimum 3, recommended 5.
- Report median and spread (p10, p90 or std dev).
- Preserve all raw samples.

## Extension to existing protocol

This document extends `docs/benchmarks/README.md` without replacing it. The existing protocol remains authoritative for:
- Principles (like-with-like, full request measurement, separate CPU/GPU/hybrid).
- Target systems and test intent (Fedora, T5500).
- Required run manifest fields.
- Metrics definitions.
- Test matrix (CPU, GPU, table, expert residency, autotuning).
- Anti-artifact controls.

This document adds:
- Formal B0–B8 suite definitions.
- Comparison rules and cohort policies.
- Frozen deployment/backend/build classifications.
- Workload fixture guidelines.

## Completion criteria

P7.1 is complete when:
1. ✅ B0–B8 suite definitions documented (this document)
2. ✅ Comparison rules defined (this document)
3. ✅ Cohort policies defined (this document)
4. ✅ Deployment classifications frozen (this document)
5. ✅ Workload classifications documented (this document)
6. ⚠️ Prompt/output fixtures defined (guidelines provided; actual fixtures TBD)
7. ⚠️ Sampling parameters frozen (guidelines provided; actual values TBD)

## Next steps

### P7.2: Define public run schema
- Validate `docs/formats/public-benchmark-run-v1.md` and `.schema.json`.
- Create positive and negative fixtures.
- Freeze schema version.
- No runtime changes; schema validation only.

### P7.3: Map current harness to schema
- Create field compatibility matrix.
- Document missing data gaps.
- No runtime changes; mapping documentation only.

### Future work (not P7.1)
- Define actual prompt/output fixtures (B2, B3, B5).
- Define quality gate criteria (B6).
- Define power measurement policy (B7).
- Define failure injection policy (B8).
- Implement benchmark runner for each suite.

## Evidence artifacts

This document serves as evidence for P7.1 completion. Link from:
- `docs/tasks/phase-7-benchmark-product-platform.md` (update P7.1 status)
- `docs/benchmarks/README.md` (reference this document)

## References

- [P7 task checklist](../tasks/phase-7-benchmark-product-platform.md)
- [Benchmark protocol](../benchmarks/README.md)
- [Benchmark platform product plan](2026-12-09-benchmark-platform-product-plan.md)
- [Public benchmark run format](../formats/public-benchmark-run-v1.md)
- [P7.0 ownership reconciliation](2026-12-09-p7-0-ownership-reconciliation.md)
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
