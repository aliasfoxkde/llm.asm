# Public benchmark run format v1

**Status:** proposed versioned publication format. P7.2 owns acceptance and validation.  
**Parent protocol:** [native benchmark protocol](../benchmarks/README.md).  
**Programme:** [benchmark platform plan](../planning/2026-12-09-benchmark-platform-product-plan.md).

## Purpose

A public run is an immutable, privacy-reviewed observation of one exact workload executed by one runtime/build on one declared hardware and deployment configuration. A run is not a universal claim that a model or framework is faster.

The format separates:
- execution provider/backend;
- deployment mode;
- build profile;
- model and workload identity;
- repeated raw samples and summary statistics;
- quality, reliability and validation status.

## Identity and provenance

A valid record pins:
- schema and protocol version;
- suite/preset/workload hashes;
- runtime commit, dirty state, binary hash and build flags;
- model, tokenizer, chat template and adapter hashes;
- hardware/driver/runtime/OS identity;
- exact execution and deployment cohorts.

If any comparison-relevant field changes, the run belongs to a different cohort or protocol version. Do not silently overwrite an earlier run. Corrections supersede a record while retaining the previous manifest and disposition.

## Classification

### Deployment mode

- native_host: process runs directly on an existing host OS.
- installed_webos: process runs on future ISO-installed WebOS.
- live_iso: live environment without normal installed-system state.
- container: containerized on host OS.
- wsl2: Windows Subsystem for Linux 2.
- virtual_machine: guest OS with documented device pass-through.
- browser_webgpu / browser_wasm: browser-local inference.
- mobile_native: installed native phone/edge execution.
- remote_endpoint: network inference.
- unknown: do not rank.

### Execution backend

Use explicit labels for cpu_scalar, cpu_simd, cuda_ptx, rocm_hip, oneapi_level_zero, vulkan, webgpu, wasm_cpu, mixed or remote. Deployment mode and backend are independent axes.

### Build profile

portable, native_tuned, diagnostic, browser, or unknown. An executable built with target-specific options inside a container is still a container deployment.

## Workload and measurement

Each run pins suite, scenario, prompt/input and output lengths, sampling, warmups, repetitions, arrival/concurrency policy, stop semantics and tool trace identity. Store every raw repetition. Summaries are derived from raw data.

Metrics must include units, statistic, sample count, measurement interval and source. Include median and spread; p95/p99 where relevant; confidence intervals only where sample design supports them. Missing is not zero.

## Metric event semantics

- TTFT: request acceptance/start to first streamed output event.
- E2E: request acceptance/start to completion.
- TPOT: (E2E - TTFT) / (output token count - 1), only when at least two output tokens exist.
- ITL: time between streamed output events. Preserve event boundaries for speculative decoding; one event can contain multiple accepted tokens.
- Prefill throughput: input tokens processed over the explicitly measured prefill interval.
- Decode throughput: output tokens divided by the explicitly measured decode interval.
- Goodput: requests or tokens meeting predeclared latency and quality SLOs divided by measurement time.
- Agent useful-result latency: task start to first validated usable result, with tool and model time separately recorded.

Do not infer one metric from another if interval/event semantics differ.

## Energy and thermal

Power and performance must be captured for the same run. Record measurement scope (whole system, GPU board, CPU package, outlet meter, estimate), sensor/tool, sampling interval, baseline and derivation. Tokens/J is valid only for the stated energy boundary. Record thermal throttling, clocks, limits and battery/AC state where relevant.

## Quality and trust

A result may be schema-valid without being quality-valid. Store the named quality suite/version and gate result. Keep separate trust labels:
- submitted: contribution received, not validated;
- protocol-valid: schema and mechanical checks pass;
- quality-validated: model-specific quality gate passes;
- reproduced: independent rerun matches under declared tolerance;
- hardware-attested: only with reviewed cryptographic attestation.

Hardware-attested must not be inferred from uploaded system metadata.

## Privacy/security

By default exclude hostnames, usernames, serial numbers, MACs, IPs, private paths, prompt/response content and secrets. A local sanitizer previews every public field before upload. Run IDs must be random/non-identifying.

Raw logs/traces are separate digest-addressed artifacts with media type and size limit. Public pull requests are untrusted data. CI runs trusted base-branch code and never executes contributor binaries, shell commands, packages or workflow changes.

## Cohort policy

Rank only comparable results matching model semantics/artifact, tokenizer/template, quantization, protocol/suite, workload, output semantics and relevant runtime settings. Split native-tuned/portable, installed WebOS, live ISO, container, WSL2/VM, browser WebGPU/WASM, mobile and remote. Separate CPU/GPU/multi-GPU/hybrid execution. If any material dimension differs, show a mismatch and do not merge cohorts.

Per-run samples are not independent hardware samples. Aggregate repeats within a device first. Mark low-sample cohorts provisional. Avoid an overall score until normalization, weights and eligibility are independently reviewed.
