# Architecture proposal: phase-specific execution and typed model state

**Status:** Proposed; design/documentation only.  
**Owner:** llm.asm inference architecture.

## 1. Goals

Create two explicit, reusable contracts:

1. **Execution-path contract:** prefill and decode may use different compute/weight representations while producing one compatible logical model and sequence.
2. **State contract:** snapshots, active sessions, speculative state and future hybrid-model components have explicit identity, shape, position, ownership and commit semantics.

The contracts must fit the existing NASM host + CUDA Driver API + embedded PTX architecture. They must not introduce a mandatory C++ CUDA Runtime, Python runtime, or model-specific third-party dependency.

## 2. Execution-path model

Represent each supported model with a checked execution manifest.

| Manifest field | Purpose |
|---|---|
| model/config fingerprint | Exact architecture and checkpoint identity |
| tokenizer/template fingerprint | Stable token and conversation semantics |
| supported GPU architectures | Explicit PTX/JIT eligibility |
| prefill weight codec + activation type | Matrix-heavy prompt path |
| decode weight codec + activation type | Token-generation path |
| KV cache codecs/layout | Cache writer/reader agreement |
| rotary/position policy | Absolute position semantics |
| kernel module/build identity | Reproducible execution |
| optional drafter metadata | Architecture-compatible speculation only |

Each phase path is independently optional. The engine chooses a path only when its manifest and runtime capability checks pass. Fallback must be explicit and observable (diagnostic reason and selected path); never silently reinterpret an unsupported tensor layout.

### Phase specialization options

**A. Shared-weight format specialization.** One logical checkpoint is consumed through a prefill-oriented compute representation and a decode-oriented compact representation. The exporter/loader must prove equivalence of decoded tensor values or document a bounded numerical error. No duplicate checkpoint is required if the format can be transformed or accessed efficiently in both phases.

**B. Separate trained prefiller.** An optional second checkpoint is trained (for example via a frozen-decoder QADD recipe) to generate representations suitable for the fixed decoder. Its model identity, training recipe and decoder compatibility are part of the manifest. This is a research model pair, not the same checkpoint with a different file extension.

**C. Offloaded prefiller.** If B is useful but cannot coexist in VRAM, stream weight blocks from NVMe through bounded staging. Decode weights remain available for generation. The prefill path must restore any borrowed decode allocation before decode begins.

## 3. ODP streaming pipeline

A future offloaded prefiller should use a bounded pipeline:

**NVMe read → pinned host staging → async H2D → GPU weight slot → prefill compute → slot release**

- Two or more bounded staging slots permit read/transfer/compute overlap.
- Each slot has explicit producer/consumer ownership and a CUDA event/fence before reuse.
- Read size and slot count are part of the static memory plan.
- Cold page-cache and warm page-cache numbers are reported separately.
- Report storage read floor, pinned H2D floor, compute time, overlap efficiency and end-to-end TTFT.
- Decode cannot start until all temporary prefiller allocations are released and decode weights/metadata are restored.
- Short prompts are a first-class workload; ODP is rejected as default if its load floor dominates normal chat.

This pipeline is for **weights**. It is not the KV-cache tiering design.

## 4. Typed state model

A logical state is identified independently from its physical placement.

### Required state header

- schema magic and ABI version;
- model/config/checkpoint fingerprint;
- tokenizer and chat-template fingerprints;
- backend/kernel module identity;
- logical sequence clock (all consumed tokens, including framing and generated tokens);
- current phase/boundary (context-ready, answer-ready, in-answer, committed);
- absolute rotary/position policy and context scaling;
- architecture geometry (layers, heads, dimensions, recurrent/conv geometry);
- attention cache layout and codec;
- component manifest and checksums;
- parent state ID / lineage metadata.

### Component kinds

| Kind | Meaning | Typical lifetime |
|---|---|---|
| H | Terminal/continuation hidden state, where the model requires it | Persistent snapshot for hybrid handoff |
| K | Attention keys | Persistent sequence state |
| V | Attention values | Persistent sequence state |
| R | Recurrent state (for example GDN/state-space memory) | Persistent sequence state |
| C | Convolution history/endpoints | Persistent sequence state |
| POS | Original logical position map for sparse/compacted attention | Persistent when KV is sparse |
| TOK | Exact token IDs or verified token-chain metadata | Snapshot/continuation identity |
| AUX | Model-specific state with an explicit schema | Only when manifest declares it |
| DRAFT | Draft-model KV, hidden rows, candidate distributions | Ephemeral; never part of committed target state |

Each component descriptor carries kind, layer/site, shape, dtype, byte length, layout ID, codec ID, device/host/disk location, alignment, logical positions if applicable, and checksum. Unsupported kinds/layout versions fail closed.

### Dense and sparse attention state

For dense KV, physical index and original logical position may coincide. For compacted/sparse KV they do not. The state must carry an explicit position map, and attention must apply rotary/relative-position semantics using original positions, not the compacted array index.

A sparse-state reader must validate monotonically increasing, unique positions and check that required metadata matches the model manifest. Compaction cannot change the logical clock.

### Hybrid-model continuation

For a hybrid model, preserving attention KV alone is insufficient when recurrent or convolution state contributes to future tokens. A compacted state may reduce attention KV, but it must retain the exact committed recurrent and convolution state required for continuation. No heuristic eviction of R/C is allowed without a separate model-specific method and accuracy qualification.

## 5. State ownership and transactions

- Published snapshots are immutable.
- Forks may share immutable storage; each active generation branch has its own mutable working state.
- A request/turn is a transaction. Public state advances only after target verification/commit succeeds.
- Speculative writes are tagged by speculative boundary/position and are not visible to snapshots until accepted.
- On rejection, stale speculative slots are overwritten or invalidated before a future read can consume them. No blanket zeroing is required if committed-position logic guarantees overwrite-before-read.
- Snapshot load validates model identity, ABI, component manifest, sizes and checksums before device mutation.
- No compatibility failure triggers silent prompt replay. The caller chooses an explicit fresh-prefill fallback or receives an incompatibility error.
- Host staging is bounded and included in memory accounting; mapped/pinned host memory is never an untracked fallback for VRAM allocations.

## 6. Memory planning

Partition memory into:
1. immutable model weights;
2. persistent per-sequence state (KV, R, C, H, position map);
3. shared immutable snapshots;
4. per-active-branch mutable state;
5. prefill workspace;
6. decode workspace;
7. speculative draft/verify workspace;
8. host-pinned I/O staging;
9. disk snapshot/weight artifacts (not resident memory).

The planner estimates peak **simultaneous lifetimes**, not the sum of every logical buffer. It accounts for coexistence (model weights + persistent state + prefill workspace + draft verification workspace) and fails before dispatch if a required allocation cannot fit.

For each phase report requested bytes, allocated bytes, peak bytes, reused arena bytes, pinned-host bytes, and any placement/offload decision. No silent system-memory spill.

## 7. State compaction contract

A model-specific compactor may return a new state with fewer physical K/V rows while preserving:
- exact model identity and logical token clock;
- retained original position IDs;
- first/last/system-prompt anchors according to the qualified selector;
- all required recurrent and convolution state;
- terminal hidden state if required by continuation;
- token/template/rotary metadata and lineage.

Compaction is a pure state transformation: the original state remains valid. It must not require prompt decoding or historical token replay. The selector and policy are part of the model profile and checked against the checkpoint hash. No generic fallback selector may be silently used.

## 8. Cross-model state transfer contract

A bridge is directional and identifies a specific source checkpoint/revision, target checkpoint/revision, architecture pair, tokenizer/alignment rules, supported phases, state component map, translation weights, and validation report.

- Exact source and target model identities are required.
- Only explicitly supported backend combinations and layouts are accepted.
- Compacted/sparse source states are rejected unless the bridge has a sparse-aware translator.
- The translator receives immutable source tensors and must not mutate them.
- Target historical prefill count is reported separately from current-question prefill.
- Failed translation leaves the source state intact.
- Acceptance requires teacher-forced continuation metrics, token/quality comparisons, and free-generation evaluation. A small NLL/JS win does not prove generated conversations are interchangeable.

No universal cross-model transfer API is implemented by this document.

## 9. Speculative execution interaction

- Drafter candidates and draft probabilities are ephemeral.
- Target verifier uses one batched forward pass for the candidate block where the model supports it.
- Accepted prefix is the only sequence-state commit.
- Recurrent/conv/KV state of rejected positions is rolled back or overwritten under a geometry-checked rule.
- Adaptive draft length uses observed acceptance with explicit bounds and warm-up behavior.
- Stochastic speculation must preserve proper q/p distributions and rejection-sampling semantics; greedy equivalence alone does not qualify it.

## 10. Required observability

Every request/benchmark should expose: selected prefill path, selected decode path, weight codec, KV codec, logical clock, physical KV rows, cache hits, reused prefix tokens, prefill/decode/draft/verify times, accepted draft count, SSD bytes/read time, H2D bytes/time, memory peak by category, and fallback/rejection reason.

## 11. Compatibility policy

The current dense Qwen3/Ternary-Bonsai path remains the reference implementation. Hybrid state kinds, sparse attention positions, cross-model transfer, NVFP4, ODP and driver-specific transports are opt-in capabilities behind explicit manifests and correctness gates. No feature is inferred from a model name alone.
