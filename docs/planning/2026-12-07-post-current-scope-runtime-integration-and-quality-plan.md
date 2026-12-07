# Post-current-scope runtime integration and engineering-quality plan

**Status:** proposed follow-on program  
**Planning baseline:** implementation branch head `8584fd350f6d92b305b9d4aa35b49388cf77e347` on 2026-12-07  
**Task authority:** [Phase 7](../tasks/phase-7-inkling-runtime-integration.md) and [Phase 8](../tasks/phase-8-engineering-quality-ci.md)

## Objective

Convert the current corpus of validated CPU operators and model-backed reference slices into a maintainable, end-to-end CPU Inkling inference runtime, while making the build, regression and CI systems reliable enough to protect that integration.

The plan is deliberately sequenced after the currently authorized Phase 1 work. It does not assume the current P1.435 item is the last P1 task; the agent must use the live checklist at handoff time.

## Entry gate

Do not start implementation work from this plan until all of the following are true:

- The current owner-authorized Phase 1 scope has been completed or explicitly checkpointed by the project owner.
- No P1 task is left in a doing state without an agreed handoff.
- The current implementation branch and its final task/evidence state have been fetched again.
- The actual model artifacts, source revisions, prompts, capture schemas and reference commands are available and hash-verified.
- Current CPU/GPU occupancy and hardware safety constraints have been checked. GPU work remains prohibited unless its existing project gates explicitly pass.

Completion of a single task number (including P1.435) is not, by itself, permission to begin this program.

## Design principles

1. **One source of truth.** Phase checklists own task status and acceptance evidence. The task index, roadmap and memory summarize them and must not invent progress.
2. **Separate evidence classes.** Reader tests, operator oracles, captured model slices, integrated runtime checks, quality evaluation and performance benchmarks are distinct.
3. **Integrate before generalizing.** Build the smallest source-faithful Inkling executor needed for the selected model. Do not invent a generic graph compiler or universal backend framework unless a measured second use case requires it.
4. **Reuse validated code.** Use existing tensor decoders, typed ranges, projection kernels, recurrent/convolution operators and capture/oracle helpers. Do not fork a parallel implementation without a written reason and parity plan.
5. **Explicit ownership.** Model descriptors, file descriptors, mapped ranges, runtime workspaces, KV/cache data and recurrent state need documented owner, lifetime, mutability, bounds and synchronization rules.
6. **No hidden hot-path allocation.** Per-request or per-token scratch should be runtime-owned/reusable, not allocated inside each operator unless profiling proves it is acceptable.
7. **Fail closed.** Unsupported tensor types, layouts, architecture features, dimensions and hardware capabilities must return explicit errors before partial writes or execution.
8. **Evidence follows every integration edge.** A graph edge is not validated because its producer and consumer each pass isolated tests; validate joined values in one reproducible run.
9. **Do not conflate workloads.** Inkling, Qwen4, LFM2.5, Engram, DFlash2 and the separate llama.cpp project have distinct evidence and architecture boundaries.
10. **Preserve hardware gates.** No V100 stress work before physical clearance; no RTX run before a lock-held idle inventory.

## Target architecture boundary

The first implementation should be a narrow, inspectable CPU runtime with these explicit components:

- **Artifact identity:** pinned model revision, full-file hashes, tokenizer/template identity and adapter/sidecar association.
- **Model catalog:** validated tensor names, types, dimensions, offsets, payload lengths and role mapping. Keep source-format metadata distinct from decoded runtime representation.
- **Tensor views:** checked read-only views with explicit backing descriptor, range and lifetime. Prevent stale pointers after mapping/unmapping.
- **Execution context:** per-request/per-sequence state, positions, cache validity, recurrent state slots, stop state and sampling configuration.
- **Workspace:** caller/runtime-owned temporary buffers sized from model metadata and batch/context shape.
- **Operator dispatch:** typed operation entry points with baseline-safe implementation and optional runtime ISA dispatch.
- **Graph/executor:** source-compatible ordering and state transitions for the selected architecture. Start with a readable sequential executor; optimize/fuse only after end-to-end parity.
- **Tokenizer and conversation layer:** exact tokenizer, template, special tokens, BOS/EOS/EOT handling and stop behavior for the pinned artifact.
- **Validation surface:** structured diagnostics exposing selected model, tensor formats, execution path, cache/loop state and unsupported-feature reason.

This is an implementation boundary, not a commitment to a generic tensor compiler, an ABI-stable public SDK or multiple model architectures at once.

## Delivery sequence

### Gate A — preserve and automate the current CPU evidence

Complete P8 inventory and CI tasks before making broad runtime changes. Existing safe and optimized CPU baselines must remain reproducible. The CI bundle must be deterministic and hardware-free by default; model downloads, large fixtures, remote hosts and GPU tests should be separate opt-in lanes.

### Gate B — make validated operators callable from one runtime

Complete P7 artifact/catalog binding, tensor-view lifetime, reusable workspace and source-faithful execution-plan tasks. Do not claim support while operators remain reachable only through task-specific verifiers or reference capture harnesses.

### Gate C — complete prompt-to-token execution

Integrate initial state, attention, FFN/MoE, recurrent convolution and loop-state transitions. Add actual cache writeback/readback, not only validation against initial zero state. Integrate tokenization, input batching, sampling, stop behavior and decode.

### Gate D — validate end to end

Use a pinned upstream reference and fixed prompts. Compare at appropriate boundaries: model identity, token IDs, normalized inputs, projection outputs, attention outputs, residuals, router logits/IDs/weights, expert outputs, recurrent state, final logits and greedy tokens. Test repeat runs, reset, prompt lengths, multi-token prefill, token-by-token decode, context exhaustion and failure paths.

Only after Gate D passes should the feature matrix call the selected Inkling CPU path supported on named CPU targets.

### Gate E — measure and optimize

Record prefill, decode, TTFT, per-session and aggregate throughput, latency percentiles, memory/RSS and quality. Compare against the pinned upstream implementation with identical model artifacts, prompt/output tokens, context, thread policy and sampling. Promote a kernel based on integrated workload results, not operator timing alone.

### Gate F — resume platform expansion

After a stable CPU backend, resume P2 GPU work under existing CC and hardware gates. P3 memory residency and P4 autotuning require independently validated CPU and GPU paths. P5 UX follows stable configuration/schema. P6 remains future/stretch.

## CI and maintainability strategy

- Maintain separate test classes: pure unit/oracle, model-backed CPU slice, end-to-end CPU, hardware-specific GPU and long-running quality/performance.
- Provide one simple top-level command for the deterministic CPU regression suite.
- Preserve existing make target names while moving long recipes into scripts or included make fragments.
- Use a test manifest with source/model hashes, expected outputs, error bounds and artifact references.
- Avoid device tests on ordinary hosted CI. GPU lanes must use explicit self-hosted runner labels, the GPU lock, idle checks, safety/thermal guards and fail-closed behavior when unavailable.
- Keep long benchmark and quality evidence out of normal PR latency; publish raw manifests as artifacts.
- Use branch protection and required status checks for mainline promotion.

## Non-goals for this follow-on

Until the CPU Inkling vertical slice is complete, do not start Qwen4 or LFM2.5 runtime ports, Engram integration, DFlash2 integration, multi-GPU scheduling, host-table residency, general CPU/GPU work stealing, ARM/Android backends, a dashboard or a generic graph compiler. Keep existing research indexed; do not delete it.

## Success criteria

The program is complete only when:

1. The pinned model loads from validated artifacts without capture-fed tensor values.
2. The selected model executes all required layers, loop visits and state mutations through the normal inference entry point.
3. Prompt processing and autoregressive generation work with correct template and stopping semantics.
4. Integrated outputs pass independent and pinned-upstream correctness/quality gates on named CPU targets.
5. CI reproduces the hardware-free regression suite and documented feature status matches real acceptance evidence.
6. Model-level performance has a complete provenance manifest and is not inferred from isolated operator microbenchmarks.
7. Build/test orchestration is modular, documented and backward-compatible for existing public targets.
