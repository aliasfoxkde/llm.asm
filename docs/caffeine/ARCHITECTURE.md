# Caffeine architecture

**Status:** Proposed architecture; implementation and compatibility remain unverified.  
**Primary target:** one logical generation stream on the RTX 5060 Ti 16 GB Blackwell workstation.  
**Research model:** Qwen4-35B-A3B with a compatible trained recurrent-depth/loop adapter.  
**First experimental vehicle:** Basalt, subject to source/API and model-path audit.

## 1. Product objective

Build a low-level inference runtime that maximizes:

- exact, committed target tokens per second;
- successful task completion per second;
- quality and reliability at a declared task threshold;
- throughput per byte, joule, and dollar.

Do not optimize proposal acceptance, nominal tok/s, aggregate session throughput, or reasoning-token reduction in isolation. A change is a win only when it improves the relevant end-to-end workload without violating the target correctness and quality contract.

### Primary mode: cooperative single stream

One logical request has one authoritative target-model state lineage and one canonical ordered output stream. Multiple workers may cooperate on dependency-safe work. They must not generate independent prose continuations and concatenate them.

Default semantics:

- one active logical generation stream;
- internal CPU/GPU parallelism remains enabled where supported;
- further independent requests queue unless multi-session mode is explicitly selected;
- a serial reference path remains available for differential testing and fallback.

A startup interface may eventually expose:

    caffeine-serve --mode single-stream
    caffeine-serve --mode multi-stream --max-running 8

The flag is a product-mode selector, not a worker-count setting. Single-stream does not mean single-threaded execution.

## 2. Three distinct forms of parallelism

These dimensions can coexist, but have different scheduling, state, and acceptance rules.

### A. Cooperative execution inside one target operation

Partition dependency-safe operations in a target token step or verification graph: matrix tiles, attention blocks where the algorithm permits, independent MoE expert branches, quantize/dequantize work, staging, copies, and prefetch.

Use explicit task dependencies, bounded work queues, deterministic reductions/barriers, cancellation propagation, and one state/commit owner. Do not add a generic thread pool until profiling establishes which existing loops or kernels need it.

### B. Speculative branch parallelism

A drafter or candidate generator proposes one or more possible continuations. Candidate branches may share an immutable, exactly compatible prefix. Each divergent branch owns its private suffix state. The target verifier remains authoritative and commits only the valid prefix under the selected decoding semantics.

This is not multi-session serving. It can operate inside a single logical request.

### C. Independent multi-session serving

Several users/requests have separate logical state. They may share model weights, compatible immutable prompt-prefix cache entries, allocators, kernel code, and batch execution infrastructure. They must not share mutable per-request KV or recurrent state.

Continuous batching and session admission are optional serving policies. Keep their concurrency setting separate from cooperative worker width and GPU stream count.

## 3. State and cache contracts

A shared allocator is not the same thing as shared tensor state. Every reusable cache entry needs an explicit compatibility identity.

At minimum, key target state by:

- model/checkpoint revision and tensor-layout manifest;
- tokenizer and token IDs, including exact prefix and position semantics;
- quantization/runtime mode where it changes the target computation;
- ordered adapter stack and adapter hashes;
- loop adapter/configuration and total pass count;
- architecture-specific attention, RoPE, recurrent, convolution, and mixer semantics;
- relevant sampling/grammar state where it affects continuation behavior.

### Prefix and branch rules

- Reuse prefix KV only when the complete target identity and token/position prefix match.
- Keep shared prefix state immutable while branches are active.
- Use copy-on-write or explicit suffix ownership for divergent branch state.
- Keep recurrent, convolution, loop-carry, and mixer state versioned and branch-private wherever branches diverge.
- Roll back rejected speculative suffixes atomically across every state component.
- Cancellation and failure must release branch-owned state without corrupting the canonical request state.

Attention weights, model weights, kernels, scratch allocators, and compatible immutable prefix state may be shared. An attention result, recurrent state, or draft hidden state is not automatically reusable across different requests or target configurations.

### Drafter state

Drafter weights may be shared between requests, but per-request drafter state remains separately owned. Do not assume target KV can substitute for draft KV. Reuse is allowed only when the exact architecture, dimensions, positions, layout, and training contract establish compatibility.

A future versioned state ABI should describe target KV, recurrent/conv state, loop carry/mixer state, drafter state, branch identity, position, ownership, snapshot, rollback, and commit. The existing research branch on prefill/decode state architecture is an input to this design, not an implementation dependency to merge blindly.

## 4. Effective target identity: adapters, loops, and quantization

The deployed target is not merely the base model. Its identity is the ordered composition of:

    base checkpoint
      -> request-boundary domain/task adapter (optional)
      -> recurrent-depth/loop adapter and pass configuration (optional)
      -> deployment quantization and runtime semantics
      -> tokenizer/template and sampling contract

Any drafter must be trained or validated against this effective target. A drafter trained against the unadapted base may lose acceptance when a domain LoRA or loop adapter changes the target distribution.

Initially, select the adapter and loop profile once at request/conversation admission. Do not switch adapters or loop depth mid-generation until cache invalidation and state migration are specified and tested.

### Reasoning effort is a separate axis

Keep native/external reasoning effort independent from internal recurrent depth. They may be combined, but one must not be treated as a semantic alias for the other.

A request profile should eventually carry distinct fields such as:

- reasoning effort / external thinking policy;
- loop adapter identity;
- total loop pass count and definition of pass count;
- task/domain adapter;
- drafter identity and speculation policy;
- target quantization and sampling configuration.

Do not hard-code a mapping such as low=T1, medium=T2, high=T3, XHigh=T4 until checkpoints exist and controlled results validate it. Different model wrappers may count total passes versus additional repeats differently. Record the exact convention in the model manifest.

## 5. Request-level routing and OpenCodifier

Use a lightweight adaptive inference controller to select a validated execution profile at request boundaries. It must not invoke a second LLM on every token.

Suggested decision order:

1. Normalize the request and establish its correctness/quality contract.
2. Run exact deterministic routes/cache checks where available.
3. Use OpenCodifier or a calibrated classifier as a workload prior for domain/task selection.
4. Select a supported target, domain adapter, loop profile, and speculation policy.
5. Execute with a general-purpose fallback if confidence or compatibility is insufficient.
6. Verify task-level outcomes where a suitable evaluator exists and record telemetry.

OpenCodifier is a router/prior, not a proof that a task is easy or an answer is correct. Exact deterministic cases must be backed by explicit procedures. Low confidence, ambiguity, unsupported tasks, or failed verification should fall back to the general target profile.

### Domain adapters

Start with one general target. Add domain specialists only when held-out data establishes measurable quality or latency headroom.

For each supported adapter, measure:

- task quality and completion rate;
- target-only tokens/sec and end-to-end time;
- effective target identity and cache behavior;
- drafter acceptance by position and context;
- committed tokens per second under exact verification;
- memory footprint and load/switch cost.

Keep an adapter fixed for a request initially. Router accuracy alone is not a deployment win; the routed system must beat the general baseline on held-out end-to-end tasks.

**Loop/LoRA composition is a specific risk, not a guaranteed feature.** The public Qwen4 v2.2 loop evaluation used bridge-only recurrent parameters with no ordinary in-layer LoRAs; the author reports that jointly trained layer LoRAs previously suppressed loop-gate activation. Do not infer that all separately trained inference-time LoRAs fail, but require an explicit compatibility experiment for each intended domain-adapter + loop-adapter composition. Begin with the loop adapter alone, then test one compatible domain adapter at a time and verify that recurrent behavior and task quality remain intact.

## 6. Speculative decoding and candidate verification

Expose replaceable interfaces for:

- TargetExecutor;
- Drafter;
- optional Refiner/Selector;
- Verifier;
- SpeculationController;
- StateManager;
- WorkGraph;
- WorkerPolicy and Scheduler.

Start with one exact verifier and one target-aligned drafter. A hybrid portfolio can later compare DFlash2, MTP, n-gram/prompt lookup, and bounded candidate trees where the target architecture and checkpoints support them.

Measure the entire round:

    committed target tokens
      / (draft + selection + refinement + verify + sync
         + cache append/rollback + transfer wall time)

Record acceptance by position, not only one aggregate percentage. High acceptance is not sufficient if proposal, refinement, synchronization, or rollback costs erase the gain.

For greedy decoding, require exact equality with target-only output. For sampling, preserve the target distribution through the appropriate exact verification/rejection-sampling method. The verifier—not drafter confidence—authorizes commits.

## 7. Basalt as the MVP proving ground

Basalt is the preferred high-level experimental vehicle because it can provide a working Qwen4 execution and a real-world serving/performance baseline faster than beginning with new low-level kernels.

The integration is conditional on an audit of the current Basalt version, source/license, plugin surface, model graph, cache/state model, and adapter support. Do not assume its current public interface exposes recurrent loop adapters, arbitrary LoRA composition, or internal scheduler hooks.

Preferred order:

1. Use an official extension/plugin or clean model-wrapper seam if it supports the needed semantics.
2. If not, make the smallest isolated Basalt patch/fork necessary for a fixed loop-depth experiment.
3. Keep that patch in an experiment-only branch or patchset with exact upstream commit and reproduction instructions.
4. Avoid redesigning Basalt's scheduler, KV allocator, or GPU kernels during the first loop PoC.
5. Extract only validated contracts and measured bottlenecks into Caffeine. Do not vendor Basalt internals wholesale.

The loop implementation must reproduce the trained model's actual repeated-block semantics, including the required carry/mixer and per-pass recurrent/attention state. Repeating a set of layers around an unchanged ordinary KV cache is not sufficient unless the model's training/wrapper contract explicitly defines it that way.

## 8. Hardware policy

### Primary development and acceptance target

The RTX 5060 Ti 16 GB Blackwell workstation is the first-class local performance target. Freeze the GPU, driver, Basalt/runtime build, model/adapter hashes, quantization, context, and power/thermal conditions for benchmark runs.

### Secondary research hardware

- AMD Radeon PRO V620 32 GB: optional AMD/backend feasibility and capacity experiment. Treat as a separate backend target with its own correctness and performance baseline.
- Dell T5500 with 2× V100 16 GB: optional burst compute, older-generation CUDA/Volta experiment, or independent worker research only where the software path supports it. Do not assume the two VRAM pools combine or that a two-GPU result predicts Blackwell behavior.
- A second Blackwell GPU is not required for the MVP. If added later, the clean first use is stable-versus-experimental process isolation. Model-parallel or drafter-offload benefits require separate measurement.

Do not make any of these secondary devices a release gate or use cross-device tok/s as a direct apples-to-apples comparison.

## 9. Low-level Caffeine architecture

After the Basalt PoC validates the model and runtime contracts, implement Caffeine as a set of narrow, replaceable layers:

1. **Artifact and manifest layer:** checkpoint identity, tokenizer/template, quantization, adapters, loop configuration, drafter lineage, compatibility hashes.
2. **Architecture adapter:** graph topology, attention/KV, MoE routing, recurrent/conv/loop state, sampling semantics.
3. **State manager:** versioned KV and recurrent state, snapshots, prefix reuse, copy-on-write branches, rollback/commit.
4. **Kernel backends:** retain the existing low-level CPU/NASM and NVIDIA driver/PTX research where useful; add other backends only after architecture coverage and test requirements are known.
5. **Memory planner:** VRAM/RAM budgets, expert residency, scratch/workspaces, prefix cache, pinned-memory policy and prefetch.
6. **Target executor and verifier:** serial reference first, then optimized cooperative and speculative paths.
7. **Work graph and scheduler:** separate operator workers, GPU streams, speculative branch count, and session concurrency.
8. **Adaptive controller:** deterministic rules and calibrated workload priors; choose only validated execution profiles.
9. **Serving/telemetry:** OpenAI-compatible API, request lifecycle, cancellation, health, trace/replay, and structured metrics.

The MVP should be a Linux-hosted process with a stable driver/runtime boundary. Keep the core suitable for later stripped-down or bare-metal deployments, but do not make no-OS execution a prerequisite for proving inference correctness or throughput.

## 10. Source material to reconcile

Review these existing branches as inputs before implementation:

- planning/inkling-dflash2-rtx5060ti — cooperative single-session model and work-graph proposal.
- planning/qwen4-lfm25-engram-platform-2026-12 — broader model/runtime platform plan.
- research/adapter-aligned-speculation-engram — adapter-aligned draft, adaptive controller, and loop-conditioned speculation.
- research/prefill-decode-state-architecture-2026-12 — state ownership, snapshots, rollback, and branch semantics.
- planning/post-p1-runtime-integration-quality-2026-12 — implementation history and integration findings; extract selectively.
- planning/benchmark-platform-webapp-crossplatform-2026-12 — benchmark harness and telemetry ideas; extract selectively.

Do not wholesale-merge large divergent branches. Reconcile overlapping terms, resolve conflicts, identify stale assumptions, and promote only reviewed documents or small implementation commits.
