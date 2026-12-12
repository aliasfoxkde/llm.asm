# Compact latent reasoning and dynamic compute allocation

**Snapshot:** 2026-12-05  
**Status:** Research proposal. No compact-reasoning trainer, Qwen4 runtime change or dynamic router is claimed implemented.  
**Primary objective:** preserve or improve task correctness while reducing unnecessary external reasoning tokens, redundant latent computation, end-to-end latency and memory traffic.

## 1. Core design

Reasoning should be treated as an internal compute budget and representation problem, not a requirement to write a long natural-language scratchpad.

Separate four things:

1. **Internal computation:** recurrent Qwen4 loop passes, hidden-state workspaces, learned latent tokens/codes, compact structured intermediate representations and verification.
2. **External reasoning text:** autoregressively generated natural-language reasoning tokens. It is one possible representation, not the default internal interface.
3. **Decision traces:** machine-readable events showing selected route, loop depth, tools invoked, checks run and verifier outcomes.
4. **User-facing explanation:** a short, purpose-built summary of the answer, assumptions, evidence and checks. It is generated separately from the internal latent process and must not claim to be a verbatim transcript of hidden computation.

The goal is not to hide errors or remove verification. The goal is to stop paying autoregressive language-generation cost for intermediate information that the model can retain and transform internally.

## 2. Evidence and relevant research

### Continuous latent reasoning

**Coconut — Chain of Continuous Thought** ([paper](https://arxiv.org/abs/2412.06769), [COLM 2025 proceedings](https://proceedings.colm.cc/paper_files/paper/2025/hash/ed032b08a8822c3635cdcd961012ce60-Abstract-Conference.html)) feeds a model's hidden representation back as the next reasoning input rather than decoding every thought into words. The authors report that continuous states can retain multiple candidate continuations and help with backtracking on selected logical reasoning tasks, with fewer explicit thinking tokens. It is a training paradigm to study, not a Qwen4 switch.

### Dynamic latent compression

**CoLaR — Compressed Latent Reasoning** ([paper](https://arxiv.org/abs/2505.16552)) trains an auxiliary latent head to predict embeddings that compress groups of consecutive reasoning tokens. A variable compression factor supports different reasoning rates. The paper reports substantial reduction in reasoning-chain length, with task- and training-dependent quality trade-offs. The important idea is a *trained variable-rate representation*, rather than asking a normal language model to write shorter prose.

### Variable-length latent trajectories

**Latent Thought Flow** ([paper](https://arxiv.org/abs/2606.16222)) models latent reasoning as variable-length trajectories and uses a reward/cost-aware trajectory sampler. This is relevant to learning when another latent step is worth its cost.

### Discrete latent reasoning

**Discrete Latent Reasoning (DLR)** ([NeurIPS 2026 project](https://mqleet.github.io/DLR/)) explores learned discrete latent codes that can be rendered/decoded for inspection. Its project page reports approximately 20× shorter reasoning trajectories on selected Qwen3-VL-4B grade-school benchmarks. This is a token-compression result, not proof of a 20× wall-clock speedup or direct compatibility with Qwen4. Study its learned codebook, training stages and decode overhead.

### Span-level pause / compact latent segments

**SPOT — Span-level Pause-of-Thought** ([KDD 2026 paper](https://doi.org/10.1145/3770855.3818055)) proposes compressing variable-length reasoning spans into compact latent pause tokens rather than forcing every latent token to align to one explicit textual step. Study its supervision and interpretability trade-offs.

### Looped latent workspace with parallel slot refinement

Two directly relevant 2026 papers must be included in any Qwen4/compact-latent experiment:

- [LOTUS: Bridging the Gap Between Latent and Explicit Reasoning with Looped Transformers](https://arxiv.org/abs/2606.31779) (June 30, 2026) uses a shared looped Transformer to refine K latent blocks over R iterations. It adds parallel supervision aligned to gold CoT steps and reports faster thought phases on selected 3B-scale math tasks. This already establishes looped-transformer latent reasoning with parallel latent slots; it is a mandatory baseline, not a new contribution for this project.
- [LLoCoT: From Chain-of-Thought to Loops](https://arxiv.org/abs/2610.11472) (October 8, 2026) iteratively refines a compact latent workspace, updates its slots in parallel, and conditions an autoregressive answer decoder on the final latents. Its paper reports HumanEval/MBPP results and lower reasoning-phase latency on Qwen3-1.7B. Treat its reported point estimates and hardware measurements as paper claims to reproduce, not as proof of general equivalence or transfer to Qwen4.
- Keep Qwen4 recurrent core passes T, latent slot count K and workspace refinement iterations R as separate experimental variables. A Qwen4 loop adapter is not automatically LOTUS or LLoCoT, and reproducing one does not validate the others.

The practical gap worth testing is adaptive quality-constrained selection across these representation families, task/tool workloads, target model scale and local hardware—not the generic idea of parallel latent slots.

### Causal evaluation is mandatory

Recent work warns that visible structure in a latent trace does not prove that it caused the answer:
- [Dynamics Within Latent Chain-of-Thought](https://proceedings.mlr.press/v306/li26c.html) studies latent steps with causal interventions and reports staged, non-uniform behavior.
- [Observable Patterns Are Not Explanations](https://aclanthology.org/2026.emnlp-main.83/) finds some apparently structured latent patterns also occur in controls and do not consistently affect behavior. Its central lesson is that latent states are hidden computation, not automatically hidden explanations.

For every latent-reasoning experiment, include chain/latent deletion, replacement or intervention controls where technically possible. Compare against parameter-matched and compute-matched controls. Answer accuracy alone is insufficient evidence that a proposed latent buffer is being used.

## 3. Relevance to Qwen4 recurrent depth

The Qwen4 looped adaptation is a promising substrate because recurrent passes already provide extra hidden-state computation without decoding an intermediate text token after every pass. It does not by itself guarantee compact or efficient thinking: each pass still executes a real core and consumes compute/state.

The research direction is to combine:
- recurrent-depth adaptation (T=0..N);
- a learned compact workspace / latent state update;
- variable-rate latent compression or learned pause/code tokens where useful;
- a compute policy that allocates the minimum depth and latent-step budget needed for the task;
- optional target-aligned speculative decoding after the effective target is fixed.

Do not assume that the loop sidecar's existing workspace already performs CoLaR-style compression. It may route prior-pass hidden information, but variable-rate semantic compression is a separate training hypothesis.

### Compact internal workspace concepts

Evaluate independently before combining:
1. **Fixed small workspace:** a bounded number of learned latent slots shared across passes.
2. **Learned low-rank workspace:** reduce the dimensions used for cross-pass information, only if task quality is retained.
3. **Sparse/selective updates:** update only relevant slots/channels rather than rewriting all intermediate state.
4. **Variable-rate latent tokens:** one learned code can summarize a span of verbose reasoning; select compression factor dynamically.
5. **Typed structured state:** represent constraints, variables, assumptions, proof obligations, candidate actions and tool state in a compact schema.
6. **Recurrent state reuse:** retain useful intermediate state across loop passes rather than serializing/re-tokenizing it.

Each representation needs a trained producer/consumer contract. Prompting an ordinary model to emit cryptic symbols or compressed jargon can simply move the decoding burden to the next step.

## 4. Caveman and other compact communication schemes

Treat Amortyx/Caveman-style condensation as a useful external text-compression baseline, not as proof of latent reasoning efficiency.

Three separate comparisons are required:
- verbose natural-language scratchpad;
- compressed natural-language / structured textual scratchpad (including Caveman-like formats);
- trained hidden-state, continuous-latent or discrete-latent reasoning.

A compact textual representation still incurs tokenization, autoregressive decode and subsequent interpretation. It may also lose distinctions or force the model to reconstruct omitted context. It can be valuable for tool outputs, context compaction, prompt memory and explicit structured state, but should not be confused with silent latent computation.

Prefer compact typed records over ambiguous shorthand when textual intermediates are required. Examples include:
- `goal: prove P`
- `constraints: [a>0, b!=0]`
- `candidate: x=...`
- `check: substitute(candidate) -> pass/fail`
- `tool: run_tests(target)`
- `evidence: source_id + exact span`

These are illustrative schema values, not a proposal to force all reasoning into prose-like serialized records.

## 5. Dynamic reasoning budget controller

Use OpenCodifier / deterministic fast paths and a cheap calibrated classifier before invoking expensive model computation.

### Proposed route ladder

1. **Exact bypass (T=0 model calls):** deterministic arithmetic, known transforms, schema validation, exact cache hits, safe known tool dispatch and other independently verifiable operations.
2. **Direct target (T=0):** ordinary inference without loop adaptation or external reasoning, for simple tasks where model generation is still needed.
3. **Low internal compute (T=1):** shallow trained loop profile.
4. **Medium internal compute (T=2):** additional recurrence for moderately difficult tasks.
5. **High internal compute (T=3):** stronger recurrent computation for difficult tasks.
6. **XHigh / escalation (T=4+):** only profiles explicitly trained and benchmarked; optional external reasoning, tools or stronger model when needed.
7. **Verification / recovery:** deterministic verifier, tests, schema checks, tool outcomes or calibrated uncertainty signals decide whether the current route is adequate. Escalate at safe state boundaries when it is not.

This ladder is a proposed policy. It is not an assumption that T=2 is always equivalent to Qwen4's medium reasoning setting, or T=3 to high.

### Router architecture

- **Stage 0:** OpenCodifier rules, typed inputs, exact caches and known operations.
- **Stage 1:** cheap task/domain/complexity estimator. Compare deterministic rules, a small classifier and a small model rung. A router must cost less than the compute it saves.
- **Stage 2:** choose target/model, loop count, latent compression rate, speculative draft policy and verifier budget from measured compatibility/cost tables.
- **Stage 3:** run selected route, record actual outcome and use available verifiers.
- **Stage 4:** escalate or retry with more compute only when evidence justifies it; do not blindly repeat the same failed path.
- **Stage 5:** offline calibration and policy update from privacy-safe traces and held-out replay. No online auto-promotion without quality gates.

Start with one routing decision per request. Per-chunk or per-token dynamic loop-depth changes are later research because Qwen4 recurrent state, QSA KV and Gated DeltaNet state must remain coherent. Test whether additional passes can be continued from an existing state before exposing that behavior.

### Routing signals

Use inexpensive, interpretable features first:
- task category and known task-family difficulty;
- number of constraints/subgoals and dependency depth;
- input/context length, ambiguity and novelty;
- code/test presence, tool requirement and structured-output constraints;
- retrieval need and evidence availability;
- known verifier strength (exact check, unit tests, schema, external grader, no cheap verifier);
- calibrated historical success by route and task class;
- target uncertainty, disagreement or acceptance telemetry only after calibration.

Do not use raw self-reported confidence or an uncalibrated softmax as the sole depth selector. False-simple errors should cost more in the objective than modest over-computation.

## 6. Concise user-facing explanation, not a raw internal trace

When a user requests a thinking trace, return a **reasoning summary / decision record** generated after the result:
- concise approach or method category;
- key assumptions;
- important evidence or sources;
- checks/tests performed and outcomes;
- uncertainty or limitations;
- final conclusion.

Do not expose latent vectors, internal activation buffers or claim that a generated summary is a verbatim trace of the model's hidden computation. The explanation renderer should consume auditable artifacts (tool calls, proof/check results, cited evidence, typed state transitions) rather than attempt to decode private activations into a fictional step-by-step narrative.

Support at least three response policies:
- `none`: answer only;
- `summary`: concise explanation/audit record;
- `detailed`: more complete user-facing justification with evidence and limitations.

The selected explanation policy should not change the internal reasoning budget unless explicitly configured to do so. This keeps display preference separate from computational effort.

## 7. Training objectives

Begin with supervised distillation from a strong target using task outcomes and compact intermediate targets. Keep the base model frozen where possible.

Candidate objectives:
- task-answer correctness / exact verifier reward;
- teacher logits or behavior distillation to retain target capability;
- latent-state prediction or representation alignment, only where it demonstrably helps;
- compactness penalty on latent steps, workspace size or recurrent passes;
- cost penalty using measured FLOPs/latency/memory, not token count alone;
- calibration loss for the budget router;
- contrastive/intervention objectives ensuring latent state actually influences correct answers;
- optional RL/GRPO with correctness and compute-cost reward after supervised baselines.

Use a multi-objective target: maximize verified task success while minimizing end-to-end latency, compute, memory and unnecessary output. Penalize over-computation only when the model still meets the quality floor.

Do not train only to imitate short answers. The model must learn to retain task-relevant information in a compact internal state.

## 8. Benchmark design

Stratify held-out workloads:
- trivial deterministic and formatting tasks;
- direct knowledge / retrieval;
- constrained structured output;
- code generation with unit tests;
- tool use and multi-step agent tasks;
- arithmetic and mathematical reasoning;
- long-context multi-hop tasks;
- ambiguous, adversarial and out-of-distribution tasks.

Compare:
1. Qwen4 stock T=0 / reasoning off.
2. Qwen4 standard reasoning_effort off/low/high/xhigh where supported.
3. Looped Qwen4 fixed T=1/2/3 and later trained T=4/5.
4. Verbose explicit CoT baseline.
5. Compact textual / Caveman-like baseline.
6. Continuous-latent / CoLaR-like / SPOT-like / discrete-latent alternatives where reproducible.
7. Dynamic router selecting among validated profiles.
8. Dynamic router + compact workspace.
9. Same profiles with no explanation, summary and detailed explanation rendering.

Record:
- task success, exact correctness, pass@k and verifier failures;
- total wall time to successful completion, including retries/tool calls;
- TTFT, inter-token p50/p95, tokens/sec and useful tasks/sec;
- visible output tokens, explicit reasoning tokens and latent/recurrent steps separately;
- number of loop passes and target forwards;
- route prediction time and misclassification cost;
- latent workspace memory/bandwidth and peak VRAM/RAM;
- retries, tool calls, context growth and failure recovery;
- user-facing explanation faithfulness to verifiable actions/evidence.

Primary result: **quality-matched successful-task latency**, not token compression in isolation. Report per-stratum and workload-weighted aggregate results. Use paired prompts, fixed seeds where applicable, repeated A/B, confidence intervals, benchmark/grader hashes and sealed holdouts.

### Required causal/ablation tests

- remove or zero latent workspace;
- shuffle/replace latent states between examples;
- vary loop depth while holding adapter and prompt fixed;
- compare trained workspace with random/identity and parameter-matched controls;
- compare variable-rate latent compression with fixed-rate;
- compare router decisions with oracle-minimum-depth labels (upper bound only);
- verify that explanation generation does not alter task result or require a second full reasoning pass.

If removing or replacing a proposed latent trace has no behavioral effect, do not claim that trace is doing useful reasoning.

## 9. Performance hypotheses and acceptance gates

The workload may have a heavy-tailed difficulty distribution: a large number of routine requests and a smaller number of genuinely difficult tasks. That makes adaptive allocation plausible. It does **not** establish that the average route will be medium or below, or that overall throughput will double.

Qwen4's current model card defaults to reasoning_effort=high, offers xhigh/high/low/off, and explicitly warns that lower effort may increase total latency on multi-turn agent tasks because failures and retries can outweigh faster individual responses. Use successful-task wall time including recovery as the measure.

Test these hypotheses independently:
- H1: a calibrated router places most routine requests at T=0/1 without lowering their success rate.
- H2: T=2/3 preserves quality on a larger subset while reducing compute vs fixed high/XHigh.
- H3: compact latent workspace reduces autoregressive reasoning tokens without moving the cost into more hidden FLOPs or slower kernels.
- H4: compact reasoning plus recurrent depth performs better than either alone at equal latency/quality.
- H5: short explanation summaries can be generated from verification artifacts at negligible cost compared with raw visible CoT.
- H6: request-level routing yields most of the gain; finer-grained depth adaptation is only worth its state-management overhead if measured.

A 2x end-to-end improvement is a stretch target to test, not a planning assumption. Report savings as:
- request-level latency improvement;
- successful tasks/minute;
- total inference GPU time per successful task;
- visible reasoning tokens avoided;
- target forward/loop compute added or removed;
- retry/tool costs.

Do not multiply a token reduction percentage by a speculative decoding speedup or recurrence claim. Measure the combined stack end to end.

## 10. References

- [Coconut: Training Large Language Models to Reason in a Continuous Latent Space](https://arxiv.org/abs/2412.06769).
- [CoLaR: Think Silently, Think Fast](https://arxiv.org/abs/2505.16552).
- [Latent Thought Flow](https://arxiv.org/abs/2606.16222).
- [Discrete Latent Reasoning — NeurIPS 2026](https://mqleet.github.io/DLR/).
- [SPOT: Span-level Pause-of-Thought](https://doi.org/10.1145/3770855.3818055).
- [Dynamics Within Latent Chain-of-Thought](https://proceedings.mlr.press/v306/li26c.html).
- [Observable Patterns Are Not Explanations](https://aclanthology.org/2026.emnlp-main.83/).
- [Adaptive Computation in the LLM Era](https://www.cambridge.org/engage/api-gateway/coe/assets/orp/resource/item/6a2fa5614770e67d92f5bb0c/original/adaptive-computation-in-the-llm-era-a-unified-survey-of-routing-cascades-and-test-time-scaling.pdf).
- [Qwen4-35B-A3B model card — thinking control](https://huggingface.co/Qwen/Qwen4-35B-A3B).
- [Qwen4 Open-Channel looped checkpoint and scorecard](https://blog.tiltastech.com/projects/looped-qwen4-35b-recurrent-depth/).
