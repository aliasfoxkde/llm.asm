# U4.1 — Basalt algorithmic deep-dive

**Task:** U4.1 — Deep-dive Basalt  
**Source pin:** jesdga95/basalt main at 50ec80224101442965868b5868c9f05ae31cc383  
**Capture date:** 2026-12-08  
**Repository access:** Not available at capture time; analysis based on documented behavior from the existing research notes.

## Executive summary

Basalt is a Blackwell-targeted inference system with sophisticated expert residency, CPU/GPU overlap, multi-GPU execution and speculative decoding. Its documented behavior provides a concrete reference for state machines, ownership boundaries and failure paths that the fork can learn from without copying implementation.

**Key transferable patterns:**
1. Expert-tier state machine with generation-tagged leases
2. CPU/GPU work overlap with completion tickets and watchdogs
3. Adaptive placement with profile prior + decayed runtime counters
4. KV cache format as encode/decode contract
5. Speculative decoding with explicit algorithm families

## 1. Inkling architecture semantics

### Documented structure

Basalt's Inkling 2 notes describe:
- 24 physical layers with prelude, repeated core (×3) and coda
- 48 visits per token (3 core passes × 16 visits per pass)
- Each visit has distinct cache and short-convolution state
- Later core passes mix messages from previous pass through learned controllers
- Attention residual: learned softmax mix over completed six-layer blocks and current block
- Combines: full-attention visits, sliding-window visits, short convolution, relative bias, per-head sink values, output gates, top-k MoE routing

### Transfer assessment

**What to extract:**
- Execution topology as a cross-check for ordering and state lifetime
- Distinction between visit types (full-attention vs sliding-window)
- State ownership per visit (cache, convolution, controller)

**What not to extract:**
- Arithmetic details (Phase 1 owns operator validation)
- Exact tensor shapes (model-specific)
- Controller learning (training-time concern)

**Active phase overlap:** P1 (Inkling operator validation), P7 (runtime integration)

**Recommendation:** Use as architectural cross-check only. Do not implement against active P1/P7 work.

## 2. Mixed precision and artifact packing

### Documented behavior

Basalt uses heterogeneous quantization by tensor role:
- Routed experts: NVFP4 (some layers) or MXFP8 (others)
- Dense projections: Q8_0
- Embedding and head: BF16
- Norms/router/small tensors: F32
- Loop controllers: BF16
- Vision and DSpark components: BF16

The converter reads checkpoint, quantization metadata, tokenizer and template rather than assuming one global quantization type.

### Transferable principle

**Precision by tensor role and error budget**, not a single model-wide quant label.

An artifact manifest should record for each tensor:
- Source dtype and quant type
- Stored representation
- Group/block scale layout
- Accumulation type
- Conversion rounding rule
- Role and architecture consumer
- Validation result

A runtime should reject unsupported role/type combinations before execution.

### Quality measurement

Basalt's quality notes measure precision cost of weight and KV choices separately. Documented examples show:
- Changing a projection's format can cost more quality than expected from nominal bit width
- Keeping one tensor in higher precision may be worth the bandwidth

This supports per-tensor quality/performance allocation, not heuristic format substitution.

### Active phase overlap

Existing model format work owns artifact schema. This research informs future design but does not implement.

**Recommendation:** Adopt the principle of per-tensor precision allocation. Validate against existing P1 evidence before proposing changes.

## 3. Expert residency and CPU/GPU overlap

### Documented state machine

Basalt describes a detailed expert-tier state machine:

1. **Initial placement:** Start with model-derived expert-frequency profile
2. **Capacity check:** If requested context doesn't fit with all experts resident, move least-routed experts to page-locked host RAM
3. **Route publication:** After GPU routing, publish expert IDs and input rows needed by CPU-resident experts
4. **CPU execution:** CPU coordinator executes those expert rows while GPU computes GPU-resident experts
5. **Completion ticket:** Identifies matching visit before GPU consumes CPU result
6. **Watchdog:** Can release stalled wait
7. **Runtime adaptation:** Routing statistics update hot set, rebalancing at bounded token intervals
8. **Staging:** During GPU decode windows, idle prompt-path buffers used as temporary staging for expert promotions
9. **Dynamic adjustment:** As KV cache grows, expert copies can be demoted; conversation reset/compaction can promote experts back

### Transferable design principles

**State ownership:**
- Profile owner: model loader (cold-start prior)
- Runtime counter owner: scheduler (decayed history)
- Lease owner: memory manager (generation-tagged, immutable)
- Completion ticket owner: GPU scheduler (visit-scoped)
- Watchdog owner: runtime supervisor (timeout policy)

**Synchronization boundaries:**
- Route publication: after GPU routing decision, before CPU execution
- Completion ticket: after CPU execution, before GPU consumption
- Rebalancing: at explicit decode-window boundaries (token execution sees stable expert map)
- Staging: during GPU decode windows when prompt-path buffers idle

**Failure paths:**
- Allocation failure: rollback to previous placement, retry with smaller batch
- Watchdog timeout: release wait, mark expert as unavailable, retry route
- Stale generation: reject route that references demoted/reused buffer
- Cache growth pressure: demote cold experts, promote on conversation reset

### Numerical correctness concern

CPU/GPU overlap can change numerical summation order if:
- CPU and GPU compute different experts for the same visit
- Results are combined in different order than sequential execution
- Floating-point accumulation differs between CPU and GPU paths

**Mitigation:**
- Ensure each visit's expert computation is deterministic regardless of placement
- Use fixed accumulation order within each expert
- Validate that CPU and GPU paths produce bit-exact or tolerance-bounded results for the same expert

### Active phase overlap

P3.8 (cache leases), P3.10 (residency metadata), P3.13 (staging) own implementation.

**Recommendation:** Extract the state machine and ownership rules as design reference. Do not create parallel implementation. Compare with existing P3 evidence before proposing changes.

## 4. Adaptive expert placement

### Documented policy

Basalt's adaptive placement:
- Starts with offline profile (cold-start prior)
- Refines from observed kept-token expert lookups
- Uses decayed history and layer-visit correction for repeated loop layers
- Periodically promotes hotter same-size experts and demotes colder ones

### Potential reusable algorithm

**Ranking criterion:** Expected cost avoided, not raw frequency alone.

**Cost factors:**
- Expert byte size
- CPU compute latency
- GPU upload latency
- PCIe bandwidth
- Cache pressure
- Layer visitation rate (corrected for loop layers)

**Stability mechanisms:**
- Hysteresis to avoid placement oscillation
- Bounded copy budgets per rebalancing window
- Immutable generation-tagged leases (route cannot consume demoted/reused buffer)
- All placement changes at explicit decode-window boundaries (token execution sees stable expert map)

### Profile vs runtime counters

**Profile (offline):**
- Derived from model architecture and expected workload
- Provides cold-start prior
- Updated rarely (model load, major workload shift)

**Runtime counters (online):**
- Observed from actual prompt/workload
- Decayed history (recent behavior matters more)
- Updated frequently (per token or per decode window)
- Layer-visit correction for repeated loop layers

### Validation requirement

The exact Basalt score formula and thresholds must be checked against its implementation before claiming equivalence. Documentation describes behavior but does not independently validate the best policy for this fork.

**Recommendation:** Extract the ranking criterion and stability mechanisms as design reference. Validate against existing P3 evidence and measured hardware characteristics before proposing implementation.

## 5. KV cache formats and memory planning

### Documented variants

Basalt documents:
- FP16, INT8, FP8 and NVFP4 cache variants
- Different scale granularity per format
- Optional Hadamard rotation for low-bit key/query representations
- Full-attention cache vs fixed sliding-window rings

### Transferable ideas

1. **Account memory by attention type and state lifetime**
   - Full-attention cache: grows with context length
   - Sliding-window cache: fixed size ring buffer
   - Different eviction and reuse policies

2. **Treat cache format as defined encode/decode contract**
   - Explicit quantization/dequantization rules
   - Scale storage and granularity
   - Rounding behavior

3. **Apply transformations symmetrically**
   - Hadamard rotation applied to both query and key when math requires it
   - Asymmetric application breaks attention correctness

4. **Benchmark prompt and decode separately**
   - Prompt: sequential write, large batch
   - Decode: random read, small batch, latency-sensitive
   - Different access patterns favor different formats

5. **Report quality and throughput for each cache format**
   - Not just bytes saved
   - Quality cost may outweigh bandwidth benefit

6. **Complete startup memory plan**
   - Include graph/scratch/module headroom
   - Account for worst-case batch window
   - Reserve for expert staging and promotion

### Active phase overlap

Existing KV cache work owns implementation. This research informs future design.

**Recommendation:** Adopt the principle of explicit cache format contracts and separate prompt/decode benchmarking. Do not port Basalt's exact FP4/Hadamard parameters without deriving them from target model and independently validating output drift.

## 6. Multi-GPU execution modes

### Documented modes

**Peer execution:**
- Main card owns layer execution
- Second card computes selected experts or participates in prompt processing
- Can alter prompt accumulation order
- Fully resident/decode path may remain exact

**Split execution:**
- Cards own contiguous layer ranges
- Communicate intermediate activations through host-pinned buffers
- Explicit crossings with measurable latency cost

### Placement pricing

Basalt prices placements using:
- Host-link cost (PCIe bandwidth, latency)
- Workload behavior (prompt vs decode, batch size)
- Expert frequency and size
- Cache pressure

### Transfer assessment

**Valuable for:** Design review of user's two-V100 T5500 configuration.

**Not transferable:** Basalt's RTX 5090/5060 Ti bandwidth and feature measurements do not predict V100 behavior.

**Active phase overlap:** P2/P3 own GPU work. T5500 physical/power gates remain authoritative.

**Recommendation:** Research only until existing P2/P3 owners authorize device-specific experiment. Do not assume Basalt's multi-GPU performance characteristics apply to V100.

## 7. Request slots and model router

### Documented behavior

Basalt documents:
- Admission against shared KV pool
- Longest-prefix slot selection
- Session affinity
- LRU fallback
- Checkpoint retention
- Prompt chunks running beside active decode slots
- Model swap queueing
- Parked models and idle sleep

### Key distinction

Context capacity, concurrent slot count and per-slot scratch reservations are **related but not interchangeable**.

The server must:
- Reserve for worst configured batch window
- Allow one slot to use full context
- Account for expert staging and promotion buffers
- Handle model swap latency

### Active phase overlap

Current fork has OpenAI-compatible server, engine pool and prefix reuse. This workstream must not alter scripts/server.py or current API behavior.

**Recommendation:** Comparison can inform future server scheduling. Extract the admission and reservation principles as design reference.

## 8. Speculative decoding

### Documented methods

Basalt's Qwen3.8-27B guide describes:
- DFlash 2 block drafter
- Default draft window
- Fixed block of draft rows
- Wider follow-up block when earlier drafts accepted
- Selector-confidence rule for choosing window
- Suffix drafting from repeated context

Basalt's Inkling documentation describes:
- DSpark drafter (distinct from Qwen3.8 DFlash2)

### Algorithmic questions

1. How does selector confidence map to proposed draft width?
2. How are target's hidden states injected?
3. How are accepted prefixes committed to target KV and recurrent state?
4. How are rejected suffixes discarded without corrupting target state?
5. How do prompt and decode paths differ?
6. How is draft work batched across requests without making each request's result depend on batch neighbors?

### Critical distinction

**DFlash2 vs DSpark:** Different learned mechanisms requiring different head metadata, verification and sampling logic. Must not be conflated.

The fork must not implement all speculative families behind a single ambiguous "draft" interface. Define explicit algorithm IDs and draft metadata schemas.

### Active phase overlap

PR #1 and #2 own speculative decoding research and implementation.

**Recommendation:** Extract the algorithmic questions and the requirement for explicit algorithm families. Do not duplicate PR #1/#2 work.

## 9. Transfer matrix summary

| Concept | Transfer value | Active owner | Recommendation |
|---|---|---|---|
| Inkling execution topology | Cross-check only | P1, P7 | Use as architectural reference, not oracle |
| Per-tensor precision allocation | High | Model format work | Adopt principle, validate against P1 evidence |
| Expert-tier state machine | High | P3.8, P3.10, P3.13 | Extract design rules, no parallel implementation |
| Adaptive placement algorithm | Medium | P3 | Extract ranking criterion, validate on target hardware |
| KV cache format contracts | High | KV cache work | Adopt explicit contracts, separate prompt/decode benchmarking |
| Multi-GPU peer/split | Low (V100-specific) | P2, P3 | Research only, T5500 gates authoritative |
| Request slot admission | Medium | Server work | Extract principles, inform future design |
| Speculative decoding families | High | PR #1, #2 | Extract algorithmic questions, no duplication |

## 10. Limitations and next steps

### Limitations

1. **Repository access:** Basalt repository was not accessible at capture time. Analysis based on documented behavior from existing research notes.
2. **Hardware mismatch:** Basalt targets Blackwell (CC 12.0); fork targets Volta (CC 7.0) and legacy x86. Performance characteristics not transferable.
3. **Implementation details:** Exact score formulas, thresholds and kernel implementations not available for inspection.
4. **Active work overlap:** Multiple phases (P1, P2, P3, P7) and PRs (#1, #2) own overlapping areas.

### Next steps

1. Complete U4.2 (vLLM) and U4.3 (llama.cpp) deep-dives
2. Produce cross-project transfer matrix (U4.6)
3. Select no more than three prototype candidates (U4.7)
4. Record independent prototype contracts (U4.8)
5. Integrate conclusions into U3 ADR (U4.9)

### Evidence class

All claims in this document are **source-inspected** from the existing research notes at docs/upstream/research/2026-12-08-algorithmic-reference-projects.md. No independent reproduction or runtime observation was performed.