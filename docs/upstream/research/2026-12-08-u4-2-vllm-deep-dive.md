# U4.2 — vLLM algorithmic deep-dive

**Task:** U4.2 — Deep-dive vLLM  
**Source pin:** vllm-project/vllm main at bcf33c0fe2389ad9ad19033a0d3a6a99e1d45e90  
**Capture date:** 2026-12-08  
**Evidence class:** source-inspected. Primary evidence is the existing research notes (section 2) plus direct inspection of the pinned upstream sources: `vllm/v1/kv_offload/ARCHITECTURE.md` (at 5799338f), `vllm/model_executor/models/qwen3_dflash.py` (at 5799338f), and `vllm/config/parallel.py` (at bcf33c0f). No independent reproduction or runtime observation was performed.

## Executive summary

vLLM is the strongest reference for **serving architecture**: paged KV ownership, admission, continuous batching, chunked prefill, prefix reuse, asynchronous offload and expert-parallel balancing. Its `ARCHITECTURE.md` is unusually valuable because it states, per component, what it owns and what it must not know. That ownership discipline is directly transferable to a NASM/PTX runtime without adopting Python, PyTorch or the connector API.

**Key transferable patterns:**
1. Request lifecycle separated from physical KV allocation (paged blocks + leases)
2. Explicit "owns / must not know" role boundaries per component
3. Scheduler decides, worker transfers, manager tracks state — with serializable boundary values
4. Measurement window and rebalancing interval separated; topology-aware backend with fallback
5. Speculative draft is a compatibility contract (context injection, causality, window shape), not "run a small model then verify"

## 1. Paged KV and continuous batching

**Algorithm.** PagedAttention manages K/V as fixed-size blocks (pages) independent of request length. The serving system separates request lifecycle from physical KV allocation, enabling prefix sharing, dynamic block allocation and continuous batching. Chunked prefill splits long prompt reads so they do not monopolize GPU execution while decode stays latency-sensitive. A block table maps logical sequence position to physical block; prefix blocks are shared and reference-counted across requests.

**State ownership.** `KVCacheManager` owns the block pool, free list and prefix-cache index. The scheduler owns request lifecycle, admission and preemption decisions. Per request: a block table (logical→physical), computed-token count and allocated-block count. Physical block metadata lives in the block pool, not in any request record.

**Synchronization boundaries.** The scheduler is the single decision point on the engine busy-loop thread; allocation happens at schedule time before model execution. Decode and prefill are interleaved within a step. Preemption is decided at admission/allocation time, not mid-forward.

**Failure paths.** Block-allocation failure preempts the request (free its blocks, requeue). Memory pressure evicts from the prefix cache or preempts a lower-priority request. Preemption preserves logical state; physical blocks are reused. OOM is surfaced as preemption/eviction, not a crash.

**Numerical correctness.** Block indirection must not reorder attention KV reads. Prefix sharing requires the shared prefix to be computed identically (same model, same positions). Chunked prefill can change accumulation order versus monolithic prefill (floating-point non-determinism). The block table must stay consistent with computed-token positions.

**Active phase overlap.** Future serving work owns batching; KV-cache work owns block management. P3.8 (hot-row cache leases, `docs/tasks/phase-3-*.md`) is the analogous lease-tracking primitive already in the fork. Do not collide with active P3.

**Transfer recommendation.** Adopt block-based KV with explicit leases and reference counting, and the principle of separating request lifecycle from physical allocation. Select only mechanisms required by measured concurrency workloads — do not recreate the whole vLLM scheduler. Treat the block table as an encode/decode contract.

## 2. KV offload ownership boundaries (ARCHITECTURE.md)

**Algorithm.** The offload stack is layered: core (Scheduler / KVCacheManager / BlockPool) → connector adapter (OffloadingConnector) → native offload core (OffloadingSpec / Manager / Worker) → CPU primary tier → secondary tiers (fs, obj, p2p, kvcr). A narrow `KVConnectorBase_V1` contract exposes scheduler-side planning hooks and worker-side transfer hooks. Managers reason about keys and references; workers touch device memory; tier policies are separate from connector mechanics.

**State ownership.** The ARCHITECTURE.md role table assigns each component an "owns" and a "must not know" set. Highlights: core owns admission/allocation/prefix/lifecycle but must not know offload keys, tiers or capacity; `OffloadingManager` owns the scheduler-side cache index (key lifetime, refcounts, lookup/commit/prepare) but must not know GPU memory or I/O; `OffloadingWorker` executes async transfer for exactly one medium but must not know eviction or hit policy; `CachePolicy` decides eviction from keys and residency but must not know bytes, requests or I/O. `RequestOffloadState` is the adapter scheduler's per-request record; `ReqContext` is the manager-facing per-request context; managers and tiers key their own state by `req_id`.

**Synchronization boundaries.** Every scheduler-side hook runs on the engine busy-loop thread; no I/O, construction or blocking wait there. The tiering manager's lock is the only shared entry point when a tier runs work off-thread. Only `OffloadingWorker` touches device memory. Secondary tiers move bytes only between the primary tier and their own medium through async jobs. Async load makes the request wait for `finished_recving`; sync load runs in the same step. Stores are queued by `prepare_store_kv` and submitted by `start_kv_transfers` at the start of the next step.

**Failure paths.** A tier that is not ready returns MISS or skips the store (expected). Expected tier/IO failures become events at the connector; invariant violations still assert. Backpressure is represented as events/MISS, never hidden blocking. An engine resets only its own cache; instances share KV only when model, dtype and parallel layout match.

**Numerical correctness.** Offload must preserve KV bytes exactly, or apply a defined quantization contract. `canonical_mapping` derives canonical byte mappings from the KV layout and lives in the adapter; key derivation and layout must be deterministic. Load/store must not change attention results.

**Active phase overlap.** Maps cleanly onto P3.8 (cache leases), P3.10 (residency metadata) and P3.13 (staging/promotion), which already own implementation in the fork. Do not create a parallel implementation.

**Transfer recommendation.** Keep scheduling metadata, memory ownership, transfer execution and completion tracking separate — implementable as small C structs and function tables without Python/PyTorch. Adopt the "owns / must not know" role table as a design checklist, and represent failure/backpressure as events rather than blocking.

## 3. Scheduler / worker / manager contracts

**Algorithm.** V1 separates the EngineCore process (scheduler + KV manager) from worker processes (executor + model runner). The scheduler plans admission, block allocation and preemption, producing scheduler output; the worker executes the model and produces runner output. A connector bridges the two via scheduler hooks (planning) and worker hooks (transfer). One request flows: `add_request` → `on_new_request` (creates per-request state) → `get_num_new_matched_tokens` (lookup/commit; scheduler gets a hit length, not storage detail) → `allocate_slots` → `update_state_after_alloc` (prepare_load; adapter builds a load spec of destination block ids) → `build_connector_meta` (packs load/store jobs) → model-runner `pre_forward` binds metadata → worker `start_load_kv` → completions flow back through output aggregator → `update_connector_output` → `on_step_end`.

**State ownership.** Scheduler owns request queues (running/waiting) and KV block accounting. KVCacheManager owns the block pool and free list. Worker/model runner owns weights, activation buffers and device KV memory. The connector scheduler half owns per-request offload state; the manager owns the cache index and refcounts.

**Synchronization boundaries.** The scheduler decides on the busy-loop thread; the worker runs asynchronously. Metadata crosses the boundary as serializable values (block ids, slot mappings, load/store jobs) — never live objects. Completions return through worker metadata → output aggregator → connector output → manager `on_step_end`. `pre_forward` binds metadata for the worker before the model forward.

**Failure paths.** Allocation failure preempts. Worker transfer failure becomes an event; the request waits or retries. Async load parks the request on `finished_recving` without blocking the loop. Invariant violations assert; expected failures do not.

**Numerical correctness.** Boundary contracts must not reorder or drop tokens. Slot mapping must be consistent between scheduler and worker. `do_kv_cache_update` must write exactly the slots the scheduler planned.

**Active phase overlap.** P3 (shared host tables), P7 (runtime integration) and future serving work. Keep boundary values serializable and plain.

**Transfer recommendation.** Adopt explicit three-way separation: scheduler produces planning metadata, worker consumes it, manager tracks state. Define the contract as data (ids, counts, block lists), not as shared live structures.

## 4. Expert parallel load balancing (EPLB)

**Algorithm.** EPLB measures expert load over a rolling window (`window_size`, default 1000 steps) and rebalances on a separate, longer interval (`step_interval`, default 3000). If the interval exceeds the window, only the last `window_size` steps are used. Redundant experts absorb imbalance; the minimum redundancy is `R = (-num_logical_experts) % ep_size`, rounded up to a multiple of `ep_size`. Placement strategies are `linear` and `round_robin`. Async EPLB runs policy computation in a persistent CPU subprocess per worker; the policy and its inputs must be serializable. Migration batching schedules expert moves so each rank talks to at most one peer per batch (contention-aware, async-only). All-to-all backend selection resolves `"auto"` against measured deployment topology with a known fallback.

**State ownership.** `EPLBConfig` owns window/interval/redundancy/policy/communicator settings. Each worker keeps rolling expert-load counters and the current placement map. The communicator backend owns expert-weight communication (`torch_nccl`/`gloo`/`xccl`/`nixl`/`pynccl`/`symm_mem`). The platform gates support via `supports_eplb()`.

**Synchronization boundaries.** With async EPLB the interval starts only when the previous rearrangement has committed all layers — so token execution sees a stable expert map. Policy computation runs off the critical path. Rebalancing and migration are explicit steps separate from forward.

**Failure paths.** Config-time validation: platform without EPLB support → error; `enable_eplb` without `enable_expert_parallel` → error; `TP*PCP*DP <= 1` → error (EPLB needs parallelism); `num_redundant_experts` set without EPLB → error. Runtime: an unavailable all-to-all backend falls back to `allgather_reducescatter` with a warning; removed backends (`pplx`, `naive`) fall back with a warning.

**Numerical correctness.** Expert-weight movement must preserve expert computation exactly. Redundant experts duplicate weights; routing must consistently select equivalent copies. Rebalancing must not change placement mid-flight. All-to-all dispatch/combine must not reorder expert outputs.

**Active phase overlap.** P3 (expert residency), P3.16 (keep experimental policies opt-in, disabled by default) and P4 (autotuning/profile persistence). The fork already has P3.10 residency metadata and P3.13 staging as primitives.

**Transfer recommendation.** Adopt the separation of a measurement window from a rebalancing interval, topology-aware backend selection with a known fallback, redundant experts for imbalance, and off-thread/async policy computation with serializable inputs. Do not equate a scheduler-level decision to share experts with actual movement of model bytes or compute placement.

## 5. DFlash implementation boundary

**Algorithm.** Context K/V rows are pre-inserted into the KV cache before the draft forward pass; the DFlash layer then attends over only the query tokens via standard attention over the populated cache. `precompute_and_store_context_kv` projects context states to K/V, applies per-head RMSNorm and RoPE, and writes each layer's K/V through `do_kv_cache_update` using a per-layer slot mapping. Per-layer attention mode `(sliding_window, causal)` is resolved from config: explicit `is_causal`, then a `dflash_config.causal` override, then `layer_types[layer_idx] == sliding_attention`. Sliding attention requires a window size (`swa_window_size` or top-level `sliding_window`) and raises if absent. The context projection is fused into one GEMM across layers with fused RMSNorm/RoPE kernels.

**State ownership.** Context states come from the target model's hidden states. The KV cache owns the context K/V rows written by precompute. The DFlash layer owns query-token attention. Per-layer config owns the attention mode. The draft model owns its own weights (including the context K/V projection).

**Synchronization boundaries.** Context K/V insertion happens before the draft forward; the forward assumes the cache is already populated. Per-layer cache updates are driven by slot mapping. When `context_slot_mapping` is None (dummy run), only computation runs and no K/V is written — computation is separated from cache mutation.

**Failure paths.** Sliding attention without a window size raises (missing required metadata). Missing required config fields assert/refuse. A None slot mapping skips cache writes safely. A non-causal layer requires a non-causal-capable backend (`dflash_has_any_non_causal`).

**Numerical correctness.** Context K/V must be computed identically to how the target would have produced it (same normalization, RoPE and projection). The draft must attend to query tokens against the populated context without double-counting or missing context. Causality and sliding-window shape must match the trained checkpoint's semantics, resolved per layer (mixed layer types are common). RoPE is applied in place to context K (viewed as one batch, no copy).

**Active phase overlap.** PR #1/#2 own speculative-decoding research and implementation; P1 owns operator validation. Must not be conflated with DSpark (a distinct learned mechanism).

**Transfer recommendation.** Treat DFlash as a compatibility contract, not "run a small model then verify." Define explicit algorithm IDs and draft metadata schemas; resolve attention mode per layer from config and refuse missing metadata; separate context-K/V precompute from draft forward; and require target verification that leaves the target distribution-correct.

## 6. Transfer matrix summary

| Concept | Transfer value | Active owner | Recommendation |
|---|---|---|---|
| Paged KV + continuous batching | High | Serving/KV work; P3.8 leases | Adopt block+lease KV, lifecycle/allocation split |
| KV offload ownership boundaries | High | P3.8, P3.10, P3.13 | Adopt owns/must-not-know roles, events not blocking |
| Scheduler/worker/manager contracts | High | P3, P7 | Adopt three-way separation, serializable boundary values |
| EPLB balancing | Medium | P3, P4, P3.16 | Adopt window/interval split, fallback backend, opt-in policy |
| DFlash boundary | High | PR #1/#2, P1 | Adopt contract framing, no duplication |

## 7. Limitations and next steps

**Limitations.**
1. vLLM targets CUDA/Blackwell-era serving; block sizes, backend choices and performance numbers do not transfer to Volta/V100 or legacy x86.
2. Exact kernel implementations, score formulas and thresholds were not fully inspected; this document extracts contracts and state machines, not arithmetic.
3. Several concepts overlap active phases (P3, P4, P7) and PRs (#1, #2); this research informs design but does not implement.

**Next steps.**
1. Complete U4.3 (llama.cpp deep-dive).
2. Produce the cross-project transfer matrix (U4.6).
3. Select no more than three prototype candidates (U4.7).
4. Record independent prototype contracts (U4.8).
5. Integrate conclusions into the U3 ADR (U4.9).

### Evidence class

All claims are **source-inspected** from the existing research notes and the pinned upstream sources listed in the header. No independent reproduction or runtime observation was performed.
