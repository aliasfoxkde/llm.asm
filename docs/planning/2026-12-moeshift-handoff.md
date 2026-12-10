# Agent handoff: MoEShift SSD-backed expert working set

**Repository:** aliasfoxkde/llm.asm  
**Research branch:** research/moeshift-ssd-expert-offload-2026-12  
**Research PR:** https://github.com/aliasfoxkde/llm.asm/pull/9  
**Scope of this PR:** research, planning and tasks only. No runtime code is authorized in this branch.

## Objective

Determine whether a byte-verifiable, storage-tiered MoE expert working set is a justified optional extension to llm.asm. Use MoEShift as an architecture reference, not a code source. Preserve the existing resident path, execution semantics and accuracy gates.

## Read first

1. Check AGENTS.md if present and preserve any existing agent instructions.
2. Read docs/PRACTICES.md and docs/ROADMAP.md.
3. Read docs/research/2026-12-moeshift-ssd-expert-offload.md.
4. Read docs/tasks/2026-12-moeshift-integration.md.
5. Inspect the exact current llm.asm branch and source before concluding what model or backend is supported.

## Non-negotiable workflow rules

- Inspect git status and current branch before changing anything. Do not overwrite, stash, reset or discard another agent's work. Do not switch branches with a dirty worktree unless the owner of those changes has explicitly directed it.
- Keep this research PR documentation-only. If R16.0 returns GO, create a separate implementation branch from the correct current base; do not add runtime code to this research PR.
- Do not copy code from MoEShift or the cited papers. Extract contracts and validate them against llm.asm's architecture.
- Do not assume an MoE model is supported because a GGUF file parses or a router tensor exists. The model must run correctly through the actual llm.asm forward path.
- Do not invent hardware measurements, model support, benchmark results or paper results. Mark unavailable values as unavailable.
- Run one GPU-heavy job at a time under the repository's GPU lock. Follow docs/PRACTICES.md.
- Keep model weights, expert packs, raw prompts, generated outputs, secrets and machine-specific configuration out of Git.

## First assignment: R16.0 feasibility gate

Do only this task first. Produce a decision record at:

docs/research/2026-12-moeshift-feasibility.md

The record must identify the exact branch/commit inspected and answer:

### A. Model and runtime support

- Is there a MoE architecture that llm.asm currently executes end-to-end?
- Identify the exact checkpoint and immutable file/shard hashes, architecture/config, tokenizer, quantization and expert tensor format.
- Trace the real forward path: router location, top-k IDs, router weights, expert dispatch, tensor families, layer mapping and output reduction.
- Provide the command/build configuration and a reproducible resident inference run.
- If no supported MoE model exists, record NO-GO, name the missing prerequisite and stop. Do not build SSD support around an unimplemented model.

### B. Memory and hardware budget

Measure rather than infer:

- GPU model, VRAM capacity/free headroom, backend/runtime/driver versions and link topology.
- Host RAM capacity/free headroom; model, KV/state, scratch, runtime and expert working-set memory breakdown.
- Bytes per expert and per layer, actual experts selected per token and active set over the test trace.
- SSD model/filesystem, sustained and random read behavior, queue-depth sensitivity and cold/warm behavior.
- Host staging capacity and measured host-to-device transfer latency/bandwidth.
- Whether the model fails or degrades because of a specific memory ceiling, and how many bytes must move to remove that deficit.

Advertised SSD or PCIe peak bandwidth is not a measurement. If the test environment lacks the required device or telemetry, mark R16.0 INCONCLUSIVE rather than estimating.

### C. Correctness baseline and economics

- Run the same model fully resident with the existing quality/reference checks.
- Capture a small deterministic trace of actual router choices; do not store prompt or generated text.
- Compare the required expert bytes and transfer time against available compute overlap.
- Compare SSD paging with a host-DRAM working set. SSD is not the default if host RAM solves the problem.
- State whether the use case is performance, capacity-only, or neither. Define the minimum acceptable throughput/latency and memory ceiling before implementation.

### D. Decision

Choose exactly one outcome:

- **GO:** supported MoE model, observable router, byte-verifiable tensors, correct resident baseline, measured memory deficit and a plausible measured use case. Proceed to R16.1 in a separate implementation branch.
- **NO-GO:** model/backend support is absent, the memory deficit does not exist, or measured I/O/energy/latency economics fail. Commit the decision record and stop R16 runtime work.
- **INCONCLUSIVE:** required hardware, baseline, or telemetry is unavailable. List the missing evidence and stop without implementing.

A GO authorizes work only through the ordered gates in the task document. It does not authorize speculative decoding, a learned predictor, multi-request serving or a general storage manager.

## Ordered implementation path after GO

Follow docs/tasks/2026-12-moeshift-integration.md in order, one atomic task at a time:

1. Capture privacy-safe route traces.
2. Specify and verify the versioned expert-store manifest.
3. Build the byte-preserving packer and verifier.
4. Implement bounded asynchronous SSD-to-host reads.
5. Add bounded host-to-device staging and readiness events for the selected backend.
6. Add measured prefill/decode residency budgets.
7. Compare LRU, LFU and demand-LRFU on real traces.
8. Add advisory lookahead only if traces and measurements justify it.
9. Complete fault-injection, lifecycle and accuracy gates.
10. Qualify performance and capacity separately, including energy.

Stop immediately when a required correctness or resource-bound gate fails. Record the failure and retain the last known-good resident path.

## Hard runtime invariants

- Actual router output alone decides which experts are computed. Prediction is only an I/O/eviction hint.
- An expert slot is not READY until all bytes have been read, validated and transferred to the owning memory tier.
- Never wait for the entire speculative batch. Wait only for the actual missing expert at its dependency boundary.
- Never hold the cache/global scheduler lock during blocking file I/O or a device wait.
- Use explicit slot ownership, generation IDs, cancellation and reference/lifetime tracking to prevent late writes into reused slots.
- Bound SSD queues, host staging, pinned memory, GPU slots, workers and prefetch depth.
- Demand reads outrank prefetch. Disable or throttle prefetch under pressure.
- Preserve a correct resident/demand fallback for unsupported shapes and all I/O/transfer failures.
- Keep SSD offload optional, disabled by default until qualified, and outside the bare-metal kernel image.
- Never trade accuracy for speed or use cache-hit rate as a substitute for end-to-end results.

## Completion report

Return the R16.0 decision, exact evidence, unresolved risks and the next task. If GO, include the new implementation branch and the first atomic milestone. Update the roadmap status/progress log with the decision and commit. Do not claim a benchmark or test passed unless it was actually run and its output was inspected.
