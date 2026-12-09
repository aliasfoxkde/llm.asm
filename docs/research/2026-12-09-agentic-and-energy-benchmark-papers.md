# Agentic workload and inference-efficiency benchmark literature

**Reviewed:** 2026-12-09. **Status:** research synthesis; no llm.asm performance claim is inferred from these papers.

## Purpose

The llm.asm benchmark programme must measure both efficient model execution and real agent work. Recent research demonstrates why a single-turn tokens/sec benchmark is insufficient and why energy, tail latency, tool traces and non-model system overhead need explicit instrumentation.

## Papers and findings

### AgentPerfBench — arXiv:2609.34683

[AgentPerfBench: A Benchmarking and Evaluation Suite for Inference Performance of Agentic LLMs](https://arxiv.org/abs/2609.34683), submitted September 28, 2026.

The paper argues that common inference benchmarks underrepresent multi-turn agent requests, growing contexts, tool calls, skill use and empirical input/output distributions. It builds from traces in agent benchmarks such as SWE-Bench and TerminalBench.

**Adopt:** a deterministic agent-trace suite with session/turn boundaries, context growth, tool-result insertion, event timing and workload distributions. Keep a small CI-safe trace subset and separate long-running task suites.

### AgentSysBench — arXiv:2608.15127

[From LLM Inference to Agentic Workloads: Characterization and Implications for Serving Systems](https://arxiv.org/abs/2608.15127), submitted August 15, 2026.

The study characterizes stateful applications where tool/sandbox/retrieval work, memory and control-plane overhead can dominate inference latency. Its abstract reports heterogeneous resource affinity, idle intervals and workload bottlenecks that shift by request.

**Adopt:** separate model execution time from retrieval/tool/sandbox time; report time-to-useful-result, resource utilization, context growth, session idle time and queue pressure. Do not optimize only GPU utilization.

### AgencyBench — arXiv:2601.11044

[AgencyBench: Benchmarking the Frontiers of Autonomous Agents in 1M-Token Real-World Contexts](https://arxiv.org/abs/2601.11044), submitted January 16, 2026.

Describes long-horizon agent tasks across 32 scenarios and 138 tasks, involving extensive tool use and very large contexts.

**Adopt:** use as a future stress/evaluation reference, not a short benchmark preset. A CI suite must be small and reproducible; long-horizon tests need separate cost/timeout policy and explicit task licensing.

### TRAJECT-Bench — ICLR 2026

[TRAJECT-Bench: A Trajectory-Aware Benchmark for Evaluating Agentic Tool Use](https://openreview.net/forum?id=TZWnWvsQ0X).

Evaluates tool-use trajectories and the quality of selection, argument construction and ordering, not only final-answer correctness. It varies parallel breadth and dependent-chain depth.

**Adopt:** evaluate tool choice, schema/argument correctness, ordering, result use and end-task completion independently. Keep model-generated tool calls deterministic under replay fixtures.

### LLM-Inference-Bench — arXiv:2411.00136

[LLM-Inference-Bench: Inference Benchmarking of Large Language Models on AI Accelerators](https://arxiv.org/abs/2411.00136), submitted October 31, 2024.

Compares inference frameworks and AI accelerators.

**Adopt:** organize result exploration by model, accelerator, runtime and configuration; do not flatten across incompatible hardware/model cohorts.

### WebLLM — arXiv:2412.15803

[WebLLM: A High-Performance In-Browser LLM Inference Engine](https://arxiv.org/abs/2412.15803), submitted December 20, 2024.

Describes a browser-native WebGPU/WebAssembly inference stack and compiler-generated WebGPU kernels. The paper reports up to 80% of native performance in its evaluated setups.

**Caution:** this is a paper-reported result for its tested models/hardware. It does not imply a universal browser/native ratio or that NASM/PTX can execute in a browser.

**Adopt:** browser inference is a separate benchmark cohort with worker, storage, feature, shader and lifecycle measurements.

### TokenPowerBench — arXiv:2512.03024

[TokenPowerBench: Benchmarking the Power Consumption of LLM Inference](https://arxiv.org/abs/2512.03024), submitted December 2, 2025.

Presents a declarative, extensible approach for measuring GPU-, node- and system-level power aligned with prefill/decode.

**Adopt:** synchronize power and throughput samples in one run; preserve sensor identity, scope, interval and phase timestamps. Do not combine the best throughput run with the lowest-power run.

### Energy Use of AI Inference — arXiv:2509.20241

[Energy Use of AI Inference: Efficiency Pathways and Test-Time Compute](https://arxiv.org/abs/2509.20241), submitted September 24, 2025.

Discusses inference energy estimates, workload and utilization assumptions.

**Adopt:** require measurement boundary and method. Distinguish board telemetry, CPU package, whole-system power and external meter measurements.

### Sequential Isolation Protocol — arXiv:2610.09778

The paper is included as a candidate reference in the existing source lock. It studies controlled isolation/ordering to reduce measurement interference. Reported improvements are tied to its evaluated systems, not a universal variance guarantee.

**Adopt:** interleave A/B tests, serialize heavy GPU jobs, record warm/cold state and use cooldown/thermal controls. Do not advertise a statistical benefit outside measured configurations.

## Benchmark programme implications

1. Preserve native kernel microbenchmarks but pair them with model-level and end-to-end tests.
2. Distinguish single-stream, offline saturation, online server and multi-turn agent workloads.
3. Record first-token, inter-token, tail latency, throughput, queueing and completion quality.
4. For agent traces, capture model/tool/retrieval/sandbox time and context length per turn.
5. Use safe deterministic tool fixtures; never execute arbitrary command strings from community submissions.
6. Keep long-horizon agent benchmarks separate from CI and ordinary leaderboard suites.
7. Measure power/energy on the same run as throughput and state the sensor boundary.
8. Keep browser, mobile, native host, installed WebOS, container/VM and remote cohorts distinct.

Papers provide candidate methodology and workload design. They do not prove llm.asm support or speed. Every local claim requires exact artifacts, protocol, raw samples, hardware and quality evidence.
