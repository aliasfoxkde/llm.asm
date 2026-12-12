# Joint adaptive reasoning and cooperative inference: research program

**Snapshot:** 2026-12-05  
**Branch:** research/adapter-aligned-speculation-engram  
**Status:** Research proposal and experiment plan only. No runtime implementation or new benchmark result is claimed.

## 1. Executive direction

The research program should test a stronger proposition than “generate fewer reasoning tokens” or “add more threads”:

> For a given task-quality floor and hardware budget, can the system choose a cheaper internal reasoning representation and a more efficient cooperative execution schedule, then complete more correct work per unit time and energy than a fixed-reasoning, fixed-scheduler baseline?

The proposed system has two coupled control timescales:

1. **Request-level reasoning allocation.** Select the least expensive validated reasoning path: exact deterministic operation, retrieval, direct target execution, trained recurrent depth, compact latent workspace, external reasoning, or a bounded hybrid. Escalate when verification detects an error or uncertainty.
2. **Execution-phase resource allocation.** During prefill, recurrent reasoning, target decode, drafting, verification and state transfer, allocate CPU threads, cooperative tasks, GPU streams and memory-transfer opportunities according to the measured critical path and hardware limits.

This extends the existing Adaptive Inference Controller (AIC), OpenCodifier integration, recurrent-depth work, compact-latent work and Parallel Chat work. It does not replace their separate interfaces.

The main objective is **quality-constrained successful task throughput**, with token speed and latency retained as diagnostic metrics. The system must continue to work with the controller disabled and with a serial execution reference.

## 2. Research scope and terminology

The following quantities must not be collapsed into one setting:

| Symbol / term | Meaning |
|---|---|
| T | Number of trained recurrent passes through a designated model core (for a loop-adapted model) |
| K | Number of compact latent workspace slots or blocks |
| R | Number of iterative latent-workspace refinement steps |
| External CoT | Autoregressively generated natural-language reasoning tokens |
| Draft length N | Number of speculative candidates proposed for target verification |
| CPU threads | Host-side threads used for orchestration, preprocessing and CPU/intra-op kernels |
| Cooperative width W | Number of dependency-aware work items/workers assigned to one logical request; not necessarily equal to CPU threads |
| GPU parallelism | GPU blocks, warps, tensor tiles and eligible streams; not a CPU-thread multiplier |
| Sessions S | Independent logical requests with separate request state; never the same as W |

T, K and R are distinct. LOTUS and LLoCoT use parallel latent slots and recurrent refinement; a Qwen4 loop adapter may repeat a designated transformer core. The implementation and paper must specify these semantics rather than use “loop count” generically.

A single logical request has one authoritative target-state/KV lineage and one ordered token-commit stream. GPU blocks and CPU threads cooperate inside that request. Multiple independent sessions are a separate serving experiment.

## 3. Prior-art and novelty boundary

The following work is close enough that it must be reproduced, compared or explicitly scoped out before making novelty claims.

| Area | Closest known work | What it already establishes | What this project must not claim |
|---|---|---|---|
| Continuous latent reasoning | Coconut | Hidden states can carry intermediate reasoning without decoding every thought token | “Reasoning without visible CoT” is not new |
| Compressed latent reasoning | CoLaR; Latent Thought Flow; SPOT; Discrete Latent Reasoning | Latent representations, variable-rate compression, pause segments and discrete codes are active research directions | Latent compression or shorter reasoning trajectories alone are not new |
| Looped latent reasoning | LOTUS (June 2026); LLoCoT (October 2026) | Shared recurrent transformers can refine multiple latent blocks/slots in parallel; published results report faster thought phases on selected small-model tasks | “Looped transformer plus parallel latent slots replaces serial CoT” is not new |
| Adaptive recurrence | PonderLM / AdaPonderLM and other adaptive-depth work | Per-token or learned depth allocation is already studied | “Automatically choose more or fewer passes” alone is not new |
| Parallel draft and verification | PaPaSpec (November 27, 2026) | A latent-conditioned drafter can execute concurrently with target verification using prefix/depth-causal conditioning | “Overlap drafter and verifier” alone is not new |
| Drafting during KV movement | SpecStream (September 2026) | Draft work can use compute bubbles during streamed KV restoration, with target-priority scheduling | “Overlap drafting with KV transfer” alone is not new |
| Multi-tier speculative verification | VIA-SD (ICML 2026) | A routed slim verifier can handle a portion of rejected drafts before full-model verification | “Add a cheap intermediate verifier” alone is not new |
| MoE and operator scheduling | Established expert/tensor parallelism and grouped-GEMM literature | Expert branches and tensor tiles expose parallel work, with communication and launch trade-offs | “Run experts or matrix tiles in parallel” alone is not new |

### Candidate contribution, subject to a full literature review

The candidate system contribution is a **joint, budget-constrained controller and phase-aware cooperative scheduler** that:

- chooses a validated reasoning representation/depth and speculation profile for the request;
- chooses CPU/GPU work allocation from actual phase-level bottlenecks;
- gives target-critical operations priority while opportunistically overlapping compatible work;
- adapts resource allocation as the request transitions between prefill, recurrent reasoning, decode, draft and verification;
- measures quality and successful-task completion cost, not just accepted draft length or raw tok/s;
- operates on resource-constrained local hardware, with a serial fallback and exact target verification.

The novelty target is the *joint decision policy, scheduling mechanism and demonstrated systems behavior under a defined hardware/workload envelope*. The novelty of each component must be assessed independently. Combining known components is not automatically a research contribution.

A plausible paper framing is a resource-aware system paper, not a claim to have invented looped transformers, latent reasoning or speculative decoding. The model-method contribution can be a separate paper only if controlled experiments reveal a genuinely new learning objective, representation, training method or causal result.

## 4. Candidate papers and decision gates

### Paper A — Adaptive recurrent/latent reasoning

**Working title:** *Quality-Constrained Recurrent Reasoning: Adaptive Latent Compute for Local Language Models*

Research question: can a calibrated controller select a task-appropriate pair of recurrent depth and latent workspace budget that replaces some external reasoning-token generation while preserving task quality?

Candidate contributions:
- an evaluated profile space over external CoT, recurrent depth T, latent slots K and refinement steps R;
- a minimum-cost route policy trained/calibrated from fixed-profile quality-cost curves;
- verifier-driven escalation and safe fallback;
- quality-matched evaluation across math, coding, tool use and multi-step tasks;
- causal interventions proving that the learned latent workspace influences successful outputs.

Required direct baselines: answer-only/direct model; native low/medium/high reasoning; fixed T; fixed K/R; adaptive-depth baselines; LOTUS and/or LLoCoT where reproducible; verbose CoT; Caveman-like textual compression; typed-state baselines; and a hybrid external-plus-internal profile.

Do not call this a CoT replacement unless it retains quality on multi-step, coding, tool-use and long-horizon tasks. Some tasks need external search, planning, state updates or verifiable tool interaction; an internal loop is not a universal substitute.

### Paper B — Cooperative single-stream inference

**Working title:** *Phase-Aware Cooperative Scheduling for Single-Stream Local LLM Inference*

Research question: can one logical generation stream use host threads, cooperative task workers, GPU streams, dependency-aware operator/expert tasks and safe overlap more efficiently than a serial or statically scheduled implementation on constrained heterogeneous hardware?

Candidate contributions:
- a measured work/dependency graph for one target request;
- an elastic worker/resource policy that follows the actual critical path by execution phase;
- target-priority scheduling and bounded overlap of transfers, expert work, drafting and verification;
- contention-aware control of CPU threads, cooperative width and GPU streams as separate dimensions;
- a correctness-preserving serial fallback and an exact output/state commit contract.

Required direct baselines: serial reference; fixed CPU thread counts; fixed cooperative widths; fixed GPU stream counts; grouped versus separate expert execution; static versus phase-aware overlap; compatible PaPaSpec and SpecStream reference paths where practical; and multi-session throughput reported separately.

This paper must demonstrate a repeatable end-to-end single-request improvement, not only a faster microkernel or increased GPU utilization. The 5060 Ti and dual-V100 machines are separate hardware populations and must never be pooled into one headline result.

### Paper C — Joint reasoning/runtime co-design

**Working title:** *Budgeted Reasoning and Execution: Joint Adaptive Compute Allocation for Local LLMs*

This is the broader integration paper. It is justified only after Papers A and B have independently established usable methods. It tests whether jointly choosing reasoning profile, speculation policy and cooperative schedule beats the best independently tuned composition at the same quality and resource budget.

Candidate contribution:
- a two-timescale policy: request-level semantic/compute route plus phase-level resource scheduler;
- a measured Pareto frontier over quality, successful-task latency, energy, memory and useful throughput;
- evidence that the joint policy avoids harmful interactions (for example, more recurrent work can change the best worker schedule or drafter length);
- an ablation proving whether integrated control adds value beyond independently tuned modules.

Do not force all work into one paper. Publish A or B independently if it is complete; publish C only if the joint result adds measurable value.

## 5. Proposed controller and execution architecture

### 5.1 Request-level policy

For request x, device state h, task-quality floor q and resource budget b, AIC selects a validated plan from a finite profile set:

- exact deterministic operation or exact cache hit;
- retrieval with provenance and exact reranking;
- target-only inference;
- a trained recurrent profile T;
- a compact latent profile (K, R);
- external reasoning;
- a validated hybrid;
- bounded escalation or safe refusal/fallback.

The offline profile table records quality estimates and uncertainty, wall time, memory, energy, target compute, retries and task family. The online policy chooses the least-cost profile whose conservative quality estimate clears the declared quality floor and whose memory/resource requirements fit the device.

OpenCodifier can supply exact operations and typed decisions; it must not label a novel reasoning task as exact merely because confidence is high. A small model/classifier is only a calibrated prior. The target and task verifier remain authoritative.

### 5.2 Phase-level resource policy

The scheduler consumes a versioned work graph with:
- dependency edges and critical-path estimates;
- resource requirements (CPU, GPU compute, copy engine, memory bandwidth);
- target-criticality and deadline/priority;
- state/cache ownership and commit eligibility;
- cancellation, failure and rollback behavior.

Candidate task classes:
- CPU request parsing, tokenizer, structural compaction and scheduling;
- CPU-side dequantization or supported CPU operators;
- target GPU operator/tensor tiles;
- independent MoE expert branches or grouped expert GEMMs;
- expert/weight/Engram prefetch and asynchronous host/device copies;
- recurrent latent refinement work;
- speculative draft blocks;
- target verification and residual sampling;
- cache commit/rollback and response streaming.

The scheduler may overlap only tasks whose dependencies and state contracts permit it. Target verification and the canonical commit path take priority. Provisional draft outputs never mutate the authoritative target state.

### 5.3 Do not confuse “threads” with available parallelism

- CPU threads can improve host orchestration and CPU kernels, but do not multiply GPU arithmetic throughput.
- GPU blocks/warps and tensor-core tile scheduling are controlled by the GPU execution model, not by a host thread count.
- Multiple CPU workers can contend for memory bandwidth, cache, locks and launch queues.
- Multiple CUDA streams overlap independent work only when dependencies and resource headroom allow it.
- Independent user sessions increase aggregate load and can reduce per-session speed; that is not a single-stream speedup.
- Autoregressive token t still depends on the committed prefix through t-1. Parallelism must be found inside a target step, across independent branches, in parallel latent slots, or through speculative candidates that are verified before commit.

Every public configuration must expose separate fields for CPU thread count, cooperative worker width, GPU stream count and maximum concurrent sessions. “Auto” is a measured selection policy, not a synonym for maximum.

## 6. Experimental hypotheses

Pre-register hypotheses before evaluating the held-out test set.

| ID | Hypothesis | Required comparison | Primary outcome |
|---|---|---|---|
| H1 | Adaptive T/K/R selection preserves the quality floor at lower successful-task cost than fixed high reasoning | Fixed high, fixed medium, fixed T, fixed K/R, adaptive controller | Successful-task latency and pass rate |
| H2 | Some workloads benefit from internal recurrence/latent refinement instead of external CoT tokens | External-only, internal-only, hybrid, direct answer | Quality-matched latency; visible tokens are secondary |
| H3 | The learned latent state causally improves task outcomes | Delete/zero/shuffle/replace latent state and matched controls | Accuracy/pass-rate change under intervention |
| H4 | Phase-aware cooperative scheduling improves one-request committed-token throughput over the best static worker configuration | Serial, fixed workers, fixed streams, phase-aware | Single-request committed tok/s and p50/p95 inter-token latency |
| H5 | CPU/GPU transfer overlap or MoE scheduling removes a measured critical-path stall | Isolated microbenchmarks and full-request A/B | End-to-end latency, not utilization alone |
| H6 | Joint reasoning and worker allocation beats independent tuning | Best fixed reasoning + best fixed scheduler versus joint policy | Quality-constrained successful tasks/s |
| H7 | Lower mean reasoning compute does not increase failures/retries enough to erase the gain | Matched workload and full recovery accounting | End-to-end time to correct completion |
| H8 | The policy transfers across local hardware profiles | 5060 Ti and dual V100 evaluated separately | Within-device improvement and no unsafe route |

The intuitive “2× overall” improvement and “medium-or-lower average effort” remain stretch hypotheses. A result can be valuable even if it is smaller, workload-specific or negative, provided its boundary is clear.

## 7. Experimental design and benchmark protocol

### 7.1 Hardware profiles

Record separate manifests for:
- DEVONE: Intel Core i5-13600K, RTX 5060 Ti 16 GB, 32 GB system RAM, Fedora 44, exact NVIDIA driver/CUDA versions, CPU governor and power limits;
- burst server: Xeon X5675, 2× V100 16 GB, 96 GB RAM, Ubuntu 24.04.5, exact driver/CUDA and inter-GPU topology.

Do not combine measurements from the 5060 Laptop 8 GB / WSL2 repository baseline, the RTX 5060 Ti workstation, llama.cpp external references, and the dual-V100 server. Report each independently.

### 7.2 Model and task strata

Choose the smallest supported reference model that permits repeatable iteration, then scale to the target architecture only after reference parity and memory feasibility. Do not assume Qwen4-35B-A3B or another large model fits the 16 GB card; calculate complete resident/offload memory before starting.

Stratify tasks:
- deterministic trivial/exact operations;
- retrieval and long-context grounding;
- arithmetic and multi-step math;
- code generation, code repair and repository tasks;
- structured output and tool/agent trajectories;
- ambiguous, adversarial and out-of-distribution requests.

Use public benchmarks where appropriate (for example GSM8K, MATH-500, AIME, HumanEval/MBPP, BFCL and selected software-engineering tasks). Record exact dataset revisions, licences, evaluator commits, prompt templates, task splits and grading rules. Keep training, calibration, validation and sealed test data disjoint.

### 7.3 Baseline matrix

At minimum:
1. Serial target-only, with external reasoning off/low/medium/high as supported.
2. Fixed recurrent depths T=1/2/3 and trained higher-depth profiles only where available.
3. Fixed latent workspaces and the closest reproducible LOTUS/LLoCoT baseline.
4. Caveman-like compression and typed-state baselines.
5. Fixed versus adaptive AIC routing.
6. Serial scheduler, static CPU-thread sweeps, static cooperative-width sweeps and static GPU-stream sweeps.
7. Separate expert branches versus grouped expert execution.
8. Sequential versus overlapping draft/verify and transfer/draft, including PaPaSpec/SpecStream where compatible.
9. Best independently tuned reasoning and scheduler policies versus joint policy.
10. Multi-session serving only as a separate secondary experiment.

Use identical target weights/revisions, tokenizer/template, quantization, prompt, context, sampling parameters, stopping criteria and quality grader for every paired comparison.

### 7.4 Thread and worker sweep

Sweep values supported by the actual CPU and runtime, such as 1/2/4/8/12/16/24/32/40, while recording physical-core topology, SMT, affinity, P/E-core placement, NUMA and migrations. Do not assume a larger thread count is better.

Independently sweep:
- CPU intra-op threads;
- cooperative task width;
- CUDA streams / eligible asynchronous queues;
- expert execution strategy;
- speculative draft width/length;
- independent concurrent sessions.

Use one GPU-heavy test at a time under the repository GPU lock. Run warm/cold cache profiles separately. Record thermals, clocks, power, memory bandwidth, utilization, launch/sync time, copies and contention.

### 7.5 Required measurements

| Metric | Purpose |
|---|---|
| Task success/pass rate and quality score | Prevent speed/quality substitution |
| Wall time to correct successful completion | Primary end-to-end outcome; includes retries and tool calls |
| Successful tasks per minute/hour | Useful workload throughput |
| Single-request committed target tok/s | Decode throughput after verifier commit |
| p50/p95 inter-token latency | User-visible streaming smoothness |
| TTFT and prefill throughput | Prompt-processing performance |
| Aggregate multi-session tok/s and per-session tok/s | Separate serving-capacity outcome |
| Visible CoT tokens, latent K/R/T and total model compute | Distinguish representation savings from hidden compute |
| CPU/GPU utilization, bandwidth, queue wait and critical path | Explain why a schedule wins or loses |
| Peak VRAM/RAM, KV/workspace/draft footprint and disk I/O | Resource feasibility |
| Energy per successful task and sustained thermal behavior | Efficiency and throttling |

Never report “tok/s” without stating whether it is single-request committed output, speculative accepted tokens, batch aggregate or multi-session aggregate.

### 7.6 Statistics and repeatability

- Use paired prompts and interleaved A/B runs under the same idle hardware conditions.
- Run repeated trials; publish medians, dispersion and paired confidence intervals.
- Use multiple training seeds for learned adapters/controllers where feasible.
- Predeclare quality non-inferiority margins per task family before looking at held-out results.
- Preserve raw timing traces, benchmark/grader hashes, configs, random seeds and machine manifests.
- Report failed runs, negative results, OOMs, regressions and exclusions with reasons.
- Keep the test split sealed until model/policy selection is finished.
- Do not add isolated percentage gains together. Compare the complete stack against the same end-to-end baseline.

## 8. Correctness, causality and safety gates

A result cannot be promoted because it is faster if it violates these conditions.

**Reasoning and latent state**
- Compare to a trusted target-only reference.
- Run deletion, zeroing, shuffling, replacement and matched-random-control tests.
- Check task outcomes and calibration, not just latent decoding or pretty traces.
- Treat tool use, retrieval, search, external planning and answer verification as independent capabilities.
- Never use an explanation renderer as evidence that hidden reasoning was faithful.

**Speculation and scheduling**
- Greedy committed output must match the target-only reference exactly.
- Sampling must preserve the target distribution through the mathematically correct verifier/rejection path.
- Provisional candidates cannot mutate canonical KV or recurrent state.
- Rejected suffixes must roll back; all workers must observe correct cache/state ownership.
- Tool calls, JSON/grammar, stop tokens, reasoning markers, cancellation and end-of-turn behavior must pass.
- Stress concurrency, cancellation, worker failure and deterministic replay.

**Controller**
- Exact bypasses require deterministic proof or trusted exact-cache semantics.
- Start in shadow mode and retain a safe target fallback.
- False-simple routes are more costly than unnecessary extra compute; set the penalty explicitly.
- Do not update live policies online without replay, held-out validation and human review.

## 9. Novelty and paper-readiness gates

A paper candidate advances only when all are true:
1. The nearest prior work has been read and entered in a novelty matrix with exact dates, methods, code and limitations.
2. The contribution is a defined algorithm, system mechanism, measurement result or causal finding—not merely a list of combined components.
3. The method beats strong, reproducible baselines under a predeclared quality floor and comparable hardware/measurement conditions.
4. Ablations identify which parts cause the gain.
5. The improvement persists in end-to-end results and is not only a microbenchmark artifact.
6. Results are independently reproducible from released scripts/manifests and permitted artifacts.
7. Limitations, negative results, hardware specificity and model compatibility are explicit.

If the proposed novelty is already covered by LOTUS/LLoCoT, PaPaSpec, SpecStream or later work, narrow the claim, compare directly, or drop it. Do not manufacture a new method name to make a known method appear novel.

## 10. Proposed execution sequence

1. **Literature and claim audit:** finish W-01; update the related-work matrix before writing contribution claims.
2. **Baseline and machine profiling:** complete P0/P1, W-02..W-05 and existing R16/R23 prerequisites; freeze target-only and serial scheduler traces.
3. **Reasoning vertical slice:** reproduce one compact/looped baseline; complete I-01..I-07 and C-01..C-08 before training a larger model.
4. **Cooperative execution vertical slice:** complete W-06..W-10, then R35/R36 in isolated feature-gated code with serial parity.
5. **Adaptive reasoning route:** complete A-01..A-07 and A-11..A-15 in shadow mode before enabling request-level routing.
6. **Aligned speculation:** complete X-01..X-14; use exact target verification and add PaPaSpec/SpecStream only where the architecture and resource profile permit.
7. **Joint policy:** complete W-11..W-15 and compare independent versus joint tuning.
8. **Paper evidence pack:** complete W-16 and PUB-01..PUB-06; conduct a clean reproduction on a second run/machine where feasible.
9. **Publication decision:** select A, B, C or none based on the evidence. A completed implementation is not automatically a paper contribution.

## 11. Artifact and paper package

For every accepted experiment preserve:
- model, tokenizer, adapter, loop, quantization and draft manifests with immutable hashes;
- code commit, build flags, compiler/driver/runtime versions;
- hardware and thermal/power manifest;
- datasets, split definitions, prompt/evaluator/grader hashes and licences;
- command line, environment, random seeds and raw logs;
- per-token and per-phase traces with privacy-safe redaction;
- aggregation scripts, confidence intervals and plots;
- correctness/parity receipts and failure logs;
- ablation tables and negative results;
- claim-to-evidence map for every number in the manuscript.

Do not put model weights, private datasets, raw user conversations, credentials or restricted benchmark content in Git. Publish permitted scripts/manifests and provide clear instructions for obtaining external artifacts.

## 12. Primary references to add to the review ledger

- [LOTUS: Bridging the Gap Between Latent and Explicit Reasoning with Looped Transformers](https://arxiv.org/abs/2606.31779), June 30, 2026.
- [LLoCoT: From Chain-of-Thought to Loops](https://arxiv.org/abs/2610.11472), October 8, 2026.
- [PaPaSpec: Parallel-Parallel Speculative Decoding](https://arxiv.org/abs/2611.37439), November 27, 2026.
- [SpecStream: Resource-Efficient Speculative Decoding for Long-Context LLM Serving](https://arxiv.org/abs/2609.33184), September 27, 2026.
- [VIA-SD: Verification via Intra-Model Routing for Speculative Decoding](https://proceedings.mlr.press/v306/xian26a.html), ICML 2026.
- [PonderLM / AdaPonderLM and related looped-transformer work](https://github.com/clutch-61/awesome-loop-transformers), use the catalogue only for discovery and verify each primary paper independently.
- Existing references remain in the compact latent reasoning research, the recurrent-depth research, the parallel single-stream research and the reference ledger.

