# Adaptive Inference Controller (AIC)

**Status:** Proposed control-plane architecture; no runtime implementation is claimed.  
**Purpose:** Spend the least inference compute that satisfies a declared correctness/quality contract.

## 1. Control objective

Choose among deterministic execution, retrieval, native model inference, internal recurrent depth, speculative decoding and optional external escalation. Optimize task completion quality per second, byte and joule subject to a quality floor and explicit correctness class.

The controller must not be a second LLM call on every token. Prefer deterministic routing, cached decisions and a low-cost calibrated workload prior; escalate only when needed.

## 2. Decision ladder

Request normalization/policy → exact deterministic route/cache → structured, lexical or Engram retrieval → task/domain/complexity estimate → target profile and loop depth → compatible aligned drafter/speculative policy → authoritative target execution and verification → post-task telemetry/feedback.

Route classes:
- **Exact:** result established by a defined exact procedure (arithmetic, schema check, known tool dispatch, validated cache hit) with appropriate evidence.
- **Retrieve:** answer from a versioned knowledge/memory record with provenance and retrieval score; factual claims remain subject to validation.
- **Model:** target inference with selected profile.
- **Escalate:** insufficient confidence, high complexity, unsupported operation, contradiction or failed verifier.
- **Refuse/defer:** policy or compatibility disallows execution.

High classifier confidence is not an exact result. Never label model output exact merely because its confidence is high.

## 3. OpenCodifier integration

OpenCodifier is an optional upstream deterministic decision substrate, not a required model wrapper. Integrate through a versioned request/result contract: normalize task intent and typed arguments; evaluate bounded rules/state machines/exact operations; use exact caches and known tool schemas; narrow task/domain and retrieve candidate context; return Exact, Bounded or Escalate with evidence and policy version.

Good bypass candidates include native arithmetic, deterministic transforms, schema validation, known tool routing, exact cache hits and fixed-format serialization. Ambiguous intent, novel coding, multi-hop reasoning, creative generation and unverified factual synthesis should still reach a model or stronger verification route.

Run in shadow mode first. Compare decisions with target-model execution on a labelled held-out set; measure false bypasses and quality loss before allowing real bypass. Keep an always-available target fallback.

## 4. Internal reasoning policy

After recurrent-depth Qwen4 profiles are benchmarked, expose:
- thinking_mode: off, external, internal, hybrid;
- loop_count: 0..N for validated loop-adapted artifacts;
- reasoning_effort: client-facing preset translated by a versioned profile.

Initial candidate mapping only:

| Preset | Candidate policy |
|---|---|
| none | native target, no loop, external reasoning off |
| low | T=1, external reasoning off |
| medium | T=2, external reasoning off |
| high | T=3, external reasoning off |
| xhigh | T=4 if trained and validated; otherwise measured hybrid/external fallback |

T=5+ remains experimental until trained/evaluated. Do not simulate a T=4/T=5 target by blindly repeating a T=3-trained core.

The router selects the minimum validated compute profile likely to meet the task-quality threshold. Start with one decision per request. Per-chunk changes are later and require explicit recurrent-state/cache boundaries.

## 4A. Compact internal reasoning and explanation policy

Treat internal computation and user-visible explanation as separate artifacts.

The internal route may use recurrent hidden-state passes, a learned compact workspace, continuous latent steps, discrete latent codes or typed task state. Do not require every intermediate state to be decoded into prose. Compare verbose CoT, compact textual/Caveman-like scratchpads and trained latent representations as different methods; compressed text still has autoregressive token and interpretation costs.

A future profile may expose `reasoning_representation`: `native`, `compact_text`, `latent`, `structured` or `adaptive`, but only for trained and validated target artifacts. Keep it independent from `loop_count` and `thinking_mode`.

A user request to "show thinking" should produce a purpose-built reasoning summary/audit record, not a raw latent state or a purported verbatim transcript of hidden computation. Compose it from verifiable artifacts: method category, assumptions, cited evidence, tool calls, checks/tests and outcomes, uncertainty and final conclusion. Support `explanation=none|summary|detailed` independently of internal compute policy. Explanation rendering must not force the model to regenerate an expensive reasoning trace.

Candidate compact-reasoning methods:
- fixed small learned workspace and cross-pass mixers;
- low-rank or sparse workspace updates;
- variable-rate latent compression (CoLaR-like);
- learned latent pause/code tokens (SPOT/DLR-like);
- compact typed intermediate state for constraints, proofs, variables and tool state;
- recurrent hidden-state reuse without text serialization.

Every method needs a trained producer/consumer contract. Do not assume prompting a normal model to write cryptic shorthand is equivalent to learning latent compression.

## 5. Complexity estimation and escalation

Start with interpretable low-cost features: task class, input length, constraint count, code/test presence, tool requirement, structured-output requirement, retrieval need, prior success/failure and calibrated task labels. Compare deterministic heuristics with a small classifier and learned router.

Select the minimum-cost eligible route. Run the target with the selected loop depth and draft policy. Use deterministic/task verifiers, schema/parser, tests, retrieval evidence and calibrated uncertainty to detect likely failure. Escalate at a safe request/task boundary if verification fails or uncertainty exceeds threshold. Record decisions, actual costs and outcomes for offline calibration.

Do not use an uncalibrated softmax score as a universal complexity measure. Calibrate by task class and profile. Penalize false-simple errors more heavily than unnecessary extra compute.

## 6. Unified policy cost model

Estimate target cost by model, quantization, recurrence depth and context; draft/refine/verify and rollback cost; cache/residency pressure; retrieval latency/recall; tool/verifier overhead; calibrated completion quality; visible/reasoning tokens; TTFT; wall time; energy where available.

Select the cheapest eligible policy under the quality threshold. Keep measured policy tables and compatibility manifests versioned. If estimates are stale or artifacts mismatch, fall back to a known safe route.

## 7. Telemetry and safety

Record a compact privacy-safe decision manifest: request class, policy revision, route, model/adapter/loop depth/drafter, predicted cost/quality, actual timings, target acceptance, verifier result, escalation reason and artifact hashes. Do not log raw prompts or completions by default.

- Exact operations remain exact and test-backed.
- Target verifier remains final authority for speculative tokens.
- Model confidence never substitutes for evidence.
- Unsupported adapter/drafter/loop combinations fail closed.
- No online policy mutation or auto-promotion without offline replay, held-out evaluation and human approval.
- Retain negative outcomes so the controller does not repeat expensive failed routes.


## 8. Joint model-compute and execution-resource policy

AIC owns the request-level semantic/compute decision. A separate WorkerPolicy owns execution-phase resource assignment. Keep the two linked by a versioned execution plan, not collapsed into one opaque “threads” or “reasoning effort” knob.

The request-level plan may contain:
- target model/profile and artifact identity;
- exact/retrieval/model/escalation route;
- thinking mode and external reasoning policy;
- recurrent depth T;
- compact latent slot/refinement profile K/R;
- drafter and speculative length/verification policy;
- declared quality floor and latency/memory budget.

The execution-phase policy independently selects:
- CPU intra-op threads;
- cooperative work-graph width;
- eligible GPU streams/queues;
- expert execution strategy;
- transfer/prefetch priority;
- target-criticality and synchronization policy.

Use offline, held-out measurements to build a Pareto profile table. At request start, select the least-cost validated reasoning route that clears a conservative quality estimate and fits memory. During execution, adjust resource allocation only at safe phase/task boundaries using measured bottlenecks and contention. Do not change recurrent depth mid-token or mutate target state while speculative workers are active unless the architecture adapter explicitly defines and tests that transition.

The objective is not maximum utilization. It is minimum wall time to a correct committed result under the quality and resource constraints. An idle resource can be optimal when extra workers would contend for bandwidth or delay target verification.

Candidate control loop:
1. Exact deterministic fast path / trusted cache.
2. Retrieval route with evidence and exact reranking where needed.
3. Request-level minimum validated model/reasoning profile.
4. Phase-aware cooperative schedule from current hardware and model profile.
5. Exact target verification and post-task checks.
6. Bounded escalation on failed checks, with safe restart/continuation.
7. Privacy-safe telemetry and offline recalibration.

Begin with AIC in shadow mode and WorkerPolicy in profiling mode. Promote one decision at a time after paired held-out tests. The full joint scheduler is a research candidate; no measured benefit is implied by this design.
