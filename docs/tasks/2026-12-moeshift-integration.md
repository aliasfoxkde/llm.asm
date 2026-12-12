# R16 — SSD-backed MoE expert working set

**Status:** todo / feasibility-gated  
**Size:** L (conditional; do not estimate implementation effort until R16.0)  
**Research:** [MoEShift audit](../research/2026-12-moeshift-ssd-expert-offload.md)  
**Agent handoff:** [R16 handoff](../planning/2026-12-moeshift-handoff.md)  
**Feasibility record:** docs/research/2026-12-moeshift-feasibility.md (created only if/when R16.0 is executed)

## Entry condition

No runtime implementation starts until R16.0 returns GO. A parsed checkpoint, a model architecture label or a theoretical bandwidth number is not sufficient. A supported, fully resident MoE inference path and a measured memory-capacity problem are mandatory.

If R16.0 is NO-GO or INCONCLUSIVE, stop. Record the blocker; do not silently widen R16 into general MoE model support or generic storage management.

## Milestone index

| ID | Milestone | Depends on | Deliverable |
|---|---|---|---|
| R16.0 | Model/backend feasibility and memory/I/O budget | None | Measured GO / NO-GO / INCONCLUSIVE decision record |
| R16.1 | Privacy-safe expert-route tracing | R16.0 GO | Deterministic route-trace schema and capture tool |
| R16.2 | Versioned expert-store specification | R16.0 GO | Manifest schema, compatibility rules and format tests |
| R16.3 | Byte-preserving packer and verifier | R16.2 | Offline packer, verifier and interrupted-write recovery |
| R16.4 | Bounded asynchronous SSD-to-host reader | R16.3 | Bounded I/O queue, host cache and explicit read ownership |
| R16.5 | Backend-specific host-to-device staging | R16.4 | Pinned staging, asynchronous transfer and readiness tracking |
| R16.6 | Phase-specific residency controller | R16.4–R16.5 | Separate prefill/decode budgets and safe transitions |
| R16.7 | Demand cache policy baseline | R16.1, R16.4 | Trace-replay comparison of LRU, LFU and demand-LRFU |
| R16.8 | Advisory lookahead and compute overlap | R16.5–R16.7 | Optional bounded next-layer prefetch with demand fallback |
| R16.9 | Correctness, failure and lifecycle qualification | R16.2–R16.8 | Deterministic tests and fault-injection report |
| R16.10 | End-to-end performance, capacity and energy qualification | R16.9 | Reproducible benchmark report and ship / hold decision |

## Task definitions and acceptance criteria

### R16.0 — Model/backend feasibility and memory/I/O budget

**Scope:** inspection, measurement and decision record only. No runtime changes.

**Work:**
- Name the exact supported MoE model/checkpoint, tokenizer, quantization and immutable source hashes.
- Trace the real router outputs, top-k IDs/weights, expert tensor families and dispatch path.
- Run a fully resident reference-quality baseline using the selected branch/backend.
- Measure VRAM, host RAM, KV/state, scratch, expert working set, SSD reads and host-to-device transfer.
- Compare SSD with host-DRAM offload and state whether the problem is performance or capacity.
- Define pass thresholds before any implementation or benchmark campaign.

**Acceptance:**
- Reproducible command, branch/commit and environment details are recorded.
- All required values are measured or explicitly marked unavailable; no theoretical peak is substituted.
- The resident run passes existing correctness/accuracy gates.
- A real memory deficit and a plausible measured offload use case are demonstrated.
- Decision is GO, NO-GO or INCONCLUSIVE with evidence and next action.
- NO-GO/INCONCLUSIVE ends R16 runtime work until the blocker is resolved.

### R16.1 — Privacy-safe expert-route tracing

**Scope:** observe the real router; do not change scheduling or tensor execution.

**Work:**
- Define a versioned trace schema keyed by model/checkpoint hash, layer, step and request-local sequence.
- Capture selected expert IDs, router weights if needed for analysis, active-set size, reuse distance and timestamps/cost buckets.
- Support bounded sampling and deterministic replay.
- Hash or omit request/prompt identifiers; never persist raw prompts, generated text, tokens or user content.

**Acceptance:**
- Trace output is deterministic for a fixed run/config and carries enough metadata to reject model/quantization mismatches.
- Trace capture does not change routing, token output or scheduling behavior.
- Storage overhead and capture overhead are measured.
- Synthetic traces have a separate marker and are never presented as real model traces.

### R16.2 — Versioned expert-store specification

**Scope:** define the on-disk contract before writing the packer or runtime loader.

**Work:**
- Specify schema and packer versions, model/checkpoint identity, shard hashes and quantization compatibility.
- Specify layer/expert/tensor-family identity, shapes, strides, dtype/block format, byte length, alignment, offsets and checksums.
- Define file boundaries, generation IDs, manifest publication and compatibility/rejection behavior.
- Exclude absolute local paths and machine/user identifiers from distributable metadata.

**Acceptance:**
- Schema is documented and has valid/invalid fixture examples.
- Unknown schema versions and model, shard, shape, quantization or checksum mismatches fail closed.
- A manifest cannot describe a partially published or mixed-generation expert store as valid.
- Format is independent of any one GPU API.

### R16.3 — Byte-preserving packer and verifier

**Scope:** offline preparation only; no inference-time paging yet.

**Work:**
- Extract routed expert tensors from the proven source format and pack them into the versioned expert store.
- Preserve original quantized payload bytes; do not silently requantize, transpose or change layout.
- Verify each packed expert slice against its exact source tensor range.
- Write into a temporary generation, fsync as supported, verify all files, then publish the manifest/ready marker last.
- Make rerun/recovery behavior deterministic after interruption.

**Acceptance:**
- Every expert payload has exact byte/metadata verification against source.
- Corrupt, truncated, duplicated, missing and mixed-source fixtures are rejected.
- Interrupted writes never produce a loadable partial store.
- Pack/unpack does not change the fully resident model result.
- Generated packs and weights remain outside Git.

### R16.4 — Bounded asynchronous SSD-to-host reader

**Scope:** implement file I/O and host cache without coupling it to a specific model graph.

**Work:**
- Implement bounded positional reads, a bounded worker/queue model and explicit byte/slot ownership.
- Add host-cache admission and eviction with demand priority.
- Track EMPTY, RESERVED, READ_PENDING, HOST_READY and failure/cancel states (or an equivalent formally documented state machine).
- Coalesce identical in-flight reads only when cancellation and ownership semantics are safe.
- Propagate short reads, I/O errors, cancellation and queue saturation.

**Acceptance:**
- No blocking I/O occurs while holding the global cache/scheduler lock.
- No partial buffer is published as HOST_READY.
- Queue, workers, host cache and pinned staging all have hard limits/backpressure.
- Late completion after cancellation or slot reuse cannot corrupt a new owner.
- Unit tests cover short reads, duplicate reads, queue saturation, cancellation and read errors.

### R16.5 — Backend-specific host-to-device staging

**Scope:** add the transfer adapter for the single selected backend; do not generalize every backend at once.

**Work:**
- Allocate bounded pinned host staging where the backend requires it.
- Submit asynchronous transfers into owned device slots and associate each transfer with a completion event/readiness token.
- Track H2D_PENDING, DEVICE_READY and IN_USE states with generation IDs/reference ownership.
- Keep backend APIs below a narrow transfer interface; the cache and policy code must not depend on CUDA or Metal types.
- Preserve a resident or synchronous fallback for unsupported shapes/paths.

**Acceptance:**
- Device slots are not consumable before the matching transfer completion.
- Transfer failure, cancellation and slot reuse are safe.
- Pinned memory and device slots remain within measured budgets.
- A deterministic test proves that resident compute cannot consume a pending or stale slot.
- Backend transfer latency/bandwidth is measured on the R16.0 target.

### R16.6 — Phase-specific residency controller

**Scope:** separate prompt prefill and autoregressive decode working sets.

**Work:**
- Derive phase budgets from the measured model and workload, not MoEShift's fixed profile numbers.
- Account for model weights, KV/state, scratch, active experts, host cache, pinned staging, device slots and other processes.
- Define safe phase transitions with explicit synchronization and lifetime rules.
- Keep budgets adjustable and observable.

**Acceptance:**
- Prefill and decode are measured separately.
- Phase transitions cannot expose stale mappings or free in-use buffers.
- The controller never exceeds its configured resource ceilings.
- Any phase change that is not supported falls back cleanly.
- Memory savings are measured as actual process/device residency, not inferred from virtual allocation size.

### R16.7 — Demand cache policy baseline

**Scope:** policy evaluation on R16.1 traces; keep I/O and model correctness independent of the policy.

**Work:**
- Implement/replay LRU, LFU and demand-LRFU under equal byte-capacity budgets.
- Count demand hits/misses, bytes transferred, evictions, reuse distance and miss cost.
- Keep speculative requests from increasing an expert's demand frequency.
- Include simple static/global-hot baselines where traces support them.

**Acceptance:**
- Deterministic trace replay produces reproducible policy results.
- Compare hit rate by count and by bytes/cost; include bytes read per generated token.
- Policy results include memory capacity and workload identity.
- No policy is selected from hit rate alone; use miss cost and end-to-end measurements.
- Learned replacement is deferred unless the baseline policies leave a material, repeatable gap.

### R16.8 — Advisory lookahead and compute overlap

**Scope:** last optimization stage; off by default.

**Work:**
- Use actual model/router structure to predict only bounded future I/O candidates.
- Restrict prefetch to a justified lookahead horizon; deduplicate and cancel obsolete requests.
- Reserve slots without preventing current demand.
- Compute ready/resident experts while missing expert data is in flight; wait only at the exact dependency for an actually selected expert.
- Throttle or disable prefetch under demand pressure.

**Acceptance:**
- Router output remains the sole authority for computation and output reduction.
- Prediction errors cannot change tokens/logits or omit an expert.
- No global wait for a speculative batch; missing predictions fall back to demand reads.
- Useful-prefetch, wasted-prefetch, queue delay, exposed I/O wait and compute overlap are reported.
- Keep prefetch disabled if it does not improve end-to-end results.

### R16.9 — Correctness, failure and lifecycle qualification

**Scope:** qualify the integrated path before end-to-end performance claims.

**Required tests:**
- Byte/manifest integrity, source mismatch and quantization mismatch.
- Layer/expert/tensor mapping and router-selected expert identity.
- Cache eviction, duplicate/in-flight requests and reference ownership.
- Partial reads, corrupted/truncated files, checksum failure and SSD I/O errors.
- Cancellation, queue saturation, late completions and generation rollover.
- H2D failure, pending-event access, phase changes and shutdown with work in flight.
- Unsupported graph/layout, offload disabled and resident fallback.
- Repeated deterministic inference against the resident reference.

**Acceptance:**
- All existing repo regression/accuracy checks pass.
- Add focused tests before backend integration; do not weaken current thresholds.
- Greedy tokens are identical when arithmetic is unchanged; otherwise apply the repo's KL/perplexity/reference policy.
- No stale, partial or wrong expert data is observed under fault injection.
- Shutdown releases workers, file handles, pinned buffers and device resources.
- A single runtime switch cleanly disables the feature.

### R16.10 — End-to-end performance, capacity and energy qualification

**Scope:** benchmark only after R16.9 passes.

**Controlled comparisons:**
- Fully resident baseline.
- Host-DRAM offload where feasible.
- SSD offload with cold and warm storage states.
- LRU, LFU and demand-LRFU; prefetch off/on only after R16.8 passes.

**Required reporting:**
- Model/checkpoint/quantization, tokenizer, context, prompt/output lengths, sampling, backend, hardware, driver/runtime, filesystem, SSD and power profile.
- TTFT, prefill throughput, decode tok/s at multiple contexts, end-to-end latency and supported concurrency.
- Bytes read/token, read-size distribution, IOPS/queue depth, H2D bytes/latency, demand wait, prefetch usefulness/waste and cache-hit/miss counts.
- Peak/steady GPU memory, host RSS, pinned memory, file-backed resident pages, KV/state and CPU overhead.
- GPU and whole-system power/energy where measurable; tokens/joule.
- Every raw per-run sample, median/spread and tail metrics where sample volume supports them.

**Acceptance:**
- Cold/warm methodology is documented and actual physical SSD reads are confirmed.
- A/B runs are interleaved on an otherwise idle GPU and repeated under repo practices; keep the >2% practical win threshold unless the measured noise floor requires a stricter threshold.
- Success thresholds are written before the benchmark.
- **Performance pass:** repeatable end-to-end improvement without accuracy or memory regressions.
- **Capacity-only pass:** a predeclared model fits within the target memory ceiling where the resident path cannot, while satisfying a predeclared minimum latency/throughput floor. Do not call this a speedup.
- If neither condition passes, retain the resident path and mark R16 as no-ship.

## Global non-goals

- No Metal-specific port or Apple-only memory reclamation path.
- No immediate learned predictor.
- No generic storage manager for dense models.
- No mandatory SSD dependency, implicit Unified Memory oversubscription or unbounded mmap/page-cache assumptions.
- No concurrent serving claim until scheduler, cache and request-isolation semantics are implemented and tested.
- No copied code from MoEShift, FlashMoE, Diff-MoE, DuoServe-MoE, PowerInfer or DynamicInfer.
- No model weights, expert packs, raw prompts, outputs, secrets or local machine paths in Git.

## Cross-cutting invariants

1. Actual router output determines computation; prediction is advisory only.
2. Bytes are verified against the exact source checkpoint before use.
3. A slot is not ready until its read and matching device transfer are complete.
4. All queues, workers, caches and staging pools have hard limits.
5. Demand outranks prefetch; speculative work must never stall demand.
6. No blocking file or device wait while holding global cache/scheduler locks.
7. Cancellation and late completion cannot mutate a reassigned slot.
8. Unsupported paths and I/O failures preserve a correct fallback or return a clear error.
9. SSD offload is optional and disabled by default until qualified.
10. No speed claim without repeatable end-to-end evidence; no accuracy regression is acceptable.

## Branch and commit discipline

- Keep the existing research PR documentation-only.
- Start implementation only after R16.0 GO, in a separate branch from the correct current base.
- One logical task/commit at a time; update this task document and docs/ROADMAP.md with evidence and status.
- Run one GPU-heavy job at a time under the repo lock.
- Preserve old paths and use a feature switch until the offload path is qualified.
