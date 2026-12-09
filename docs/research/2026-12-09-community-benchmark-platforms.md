# Community benchmark platform research

**Reviewed:** 2026-12-09. **Status:** research only; no llm.asm community portal or new public result is implemented.

## Findings

[Basalt Community](https://basalt.jgulfo.com/community/) is a strong reference for its evidence pipeline, not a benchmark specification to copy wholesale. Its repository uses one shared preset, one runner-generated record per invocation, model-organized JSON artifacts, mechanical validation and a generated public table. Each value is traceable to a machine-readable run. Adopt the versioned protocol/data workflow, not Basalt's product-specific GPU/model scope.

Other references address complementary requirements: vLLM and SGLang document serving load generation and latency/throughput metrics; MLPerf establishes fairness and reproducibility rules; AgentPerfBench addresses multi-turn agent traces, tool use, context growth and realistic request distributions; browser projects demonstrate WebGPU/WASM as a separate execution class.

## Platforms reviewed

| Project | Useful pattern | Caution |
|---|---|---|
| [Basalt](https://github.com/jesdga95/basalt) | Shared preset, per-run JSON, validation and generated community page | Narrow product/hardware scope; don't copy assumptions. |
| [MetriLLM](https://metri-llm.github.io/) | Hardware/model grouping, performance signals | Aggregate/judge scores are discovery aids, not universal ranking. |
| [llm-bench.io](https://llm-bench.io/) | Community submissions and quality categories | LLM judging is not deterministic correctness. |
| [Token Atlas](https://tokenatlas.com/) | Evidence provenance across backends and hardware | Cross-source aggregation is not same-protocol A/B. |
| [Poor Paul's Benchmark](https://poorpaulsbenchmark.com/) | Per-host and context-capacity exploration | Stress/capacity tests separate from stable leaderboard. |
| [MLPerf Inference](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc) | Fairness, replicability, system identity and audit | Do not claim MLPerf compliance without following all rules. |
| [vLLM bench](https://docs.vllm.ai/en/stable/benchmarking/cli/) | TTFT, ITL, TPOT, concurrency and percentiles | Metric event boundaries vary by tool. |
| [SGLang bench](https://github.com/sgl-project/sglang/blob/main/docs/docs/developer_guide/bench_serving.mdx) | Request/token throughput, latency, goodput | Keep engine-specific fields distinct. |
| [webgpu-bench](https://github.com/abhijitramesh/webgpu-bench) and [LocalMode](https://localmode.dev/docs/bench) | Browser execution and device reporting | Browser needs its own lifecycle/memory protocol. |

## Recommended pipeline

1. A pinned preset defines suite version, model artifact, tokenizer/template, prompt/output distribution, sampling, warmups, repetitions, load shape and quality gate.
2. An offline local CLI discovers hardware, validates eligibility and runs the suite.
3. It emits one versioned JSON run record, raw timing trace, summary and checksums.
4. A sanitizer previews public fields; removes hostnames, usernames, serials, paths, IPs, tokens/secrets and prompt/output payload by default.
5. First submissions are GitHub PRs containing sanitized artifacts only; no unauthenticated upload API initially.
6. Trusted base-branch CI validates schema, protocol/preset, source ancestry, artifact digest, duplicate identity, numeric bounds and allowed metadata. Never execute contributor code or packages in privileged workflows.
7. Human review handles unusual/outlier/disputed submissions. LLM review may summarize but cannot certify metrics.
8. Deterministic generator builds public JSON/pages from accepted records. No separate hand-edited leaderboard data.

### Trust labels

- **Submitted:** not accepted.
- **Protocol-valid:** mechanical schema/protocol checks passed; no independent reproduction implied.
- **Reproduced:** independent run matched within a documented tolerance on declared system/workload.
- **Hardware-attested:** only with a reviewed cryptographic attestation mechanism.

“Valid JSON” is not “verified hardware.”

## Comparability

A cohort must match model artifact/revision, tokenizer/template, quantization, workload suite/version, output semantics and relevant runtime settings. Separate:
- Native / Direct Host tuned and portable;
- installed WebOS and live WebOS ISO;
- container and WSL2/VM;
- browser WebGPU and browser WASM;
- mobile native and remote;
- CPU-only, GPU-only, multi-GPU and hybrid.

Never merge deployment/execution modes into one ranking. Compare same model/quant first. If quant differs, show quality delta and separate the cohort. Preserve OOM, unsupported, fallback, timeout and incorrect results as reliability evidence. Show per-run data, per-device aggregates, sample count, median/spread and p95/p99 where relevant. Repeated runs on one host are not independent hardware samples. Mark low-sample groups provisional. Avoid an overall score until normalization/weighting is reviewed.

## Benchmark families

- **B0 capability:** hardware, driver, runtime, operator and model eligibility. No performance ranking.
- **B1 kernels:** correctness, latency, bandwidth, occupancy and profiler context.
- **B2 single request:** prefill, decode, TTFT, TPOT, memory and useful-result latency.
- **B3 context scaling:** context curve, KV bytes, memory and OOM boundary.
- **B4 serving:** open-loop arrival rate and concurrency, req/s, tokens/s, TTFT, ITL/TPOT, p95/p99, SLO goodput.
- **B5 agent traces:** multi-turn context growth, tool events, deterministic fake tool results, task success and time-to-useful-result.
- **B6 quality:** logits/KL, perplexity, deterministic tasks and optional separate judge score.
- **B7 efficiency:** tokens/J, useful requests/J, watts, thermal and measurement source.
- **B8 reliability/capacity:** long run, load/unload, cancellation, OOM recovery, reset and stress.

### Metric definitions

Record event boundaries and formulas. TTFT is request start to first streamed output event. E2E is request start to completion. TPOT is (E2E - TTFT)/(output_tokens - 1), for outputs with at least two tokens. ITL is between streamed output events; with speculation one event may contain multiple tokens, so preserve event semantics and accepted-token counts. Prefill/decode throughput use their explicitly measured intervals. Goodput is requests/tokens meeting a declared latency and quality SLO. Every distribution includes sample count, median, percentiles and failure count.

### Run manifest

Record run/schema/preset IDs; protocol/workload hashes; UTC timestamp; source commit/dirty state; build/executable hash; compiler/flags; OS/kernel/deployment; CPU/ISA/topology/affinity; GPU/NPU/driver/API/features/VRAM/PCIe; host memory limits; model/tokenizer/template/adapter hashes; quant/KV; sampling; input/output token counts; warmups/repetitions; arrival/concurrency; raw trace; memory peaks; power/thermal/clock/throttle plus sensor source; correctness/quality/fallback/errors; artifact hashes and publication consent.

The existing [native protocol](../benchmarks/README.md) already has extensive hardware, memory, table, placement, thermal and quality fields. Extend/version it rather than fork a competing local schema.

## Agent workloads and papers

[AgentPerfBench](https://arxiv.org/abs/2609.34683) is directly relevant: single-turn tokens/sec omits context growth, real turn/input/output distributions and tool-result insertion. Start with a compact deterministic trace set, license review and stubbed tool responses; never execute arbitrary commands from community data.

[Sequential Isolation Protocol](https://arxiv.org/abs/2610.09778) is a useful reference for controlled measurement ordering and repetitions; its reported variance change is specific to its evaluated A100/vLLM setup, not a general promise.

Candidate native baselines: llm.asm, llama.cpp, vLLM, SGLang, TensorRT-LLM. Browser baselines: WebLLM and wllama. Each must load equivalent model semantics and pass quality gates with exact version/build/driver recorded.

## Decision

Build local runner + immutable public run records + GitHub PR submissions + static generated site first. Hosted ingestion waits until identity, privacy, rate limits, moderation, anti-abuse and operational ownership justify it.
