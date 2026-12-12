# Atomic task register — llm.asm platform research

**Status convention:** `todo`, `doing`, `blocked`, `done`, `dropped`. All new tasks begin `todo`. A task is `done` only when its acceptance evidence is attached and docs/status are updated.

## Execution rules

- One task = one independently reviewable deliverable, normally 0.5–2 days; split larger tasks.
- Every task records prerequisites, files touched, exact tests, output artifacts and acceptance.
- No model support claim from parser-only success.
- Preserve R1–R37 from the existing roadmap; task IDs use P/Q/L/E/M plus I (internal recurrence), X (adapter-aligned speculation), A (adaptive inference), C (compact reasoning), W (cooperative work-graph research), AD (adapter/domain specialization) and PUB (publication readiness) to avoid collisions.
- Parallel agents may work on independent research or test fixtures, but only one heavy GPU benchmark runs at a time per existing PRACTICES.md.
- Do not modify runtime code during initial documentation review. After baseline, implement one vertical slice.

## Phase P0 — Audit and freeze current baseline

| ID | Atomic task | Prerequisite | Acceptance evidence |
|---|---|---|---|
| P0-01 | Capture `git status`, branch, HEAD, remotes and upstream refs | None | Saved repo-state manifest |
| P0-02 | Map CLI -> server -> engine protocol -> model loader -> forward -> KV/state -> sampler -> output | P0-01 | Call-path diagram with exact file/symbol references |
| P0-03 | Inventory all current model formats and converters | P0-01 | Supported/unsupported format table |
| P0-04 | Inventory current tensor quant types and kernel dispatch | P0-03 | Type-to-kernel map; explicit gaps |
| P0-05 | Inventory tests, regression fixtures and benchmark scripts | P0-01 | Test map and baseline command list |
| P0-06 | Reproduce existing Ternary-Bonsai GPU baseline | P0-05 | Raw logs, exact weights hash, environment |
| P0-07 | Reproduce user RTX 5060 Ti local baseline separately | P0-05 | User-machine manifest; no mix with 8GB laptop results |
| P0-08 | Audit current upstream `alesha-pro/llm.asm` delta | P0-01 | Commit/file diff and selective-port candidates |
| P0-09 | Audit PR #1 and older planning branch overlap | P0-01 | Consolidation decision; no duplicate roadmap |
| P0-10 | Produce model support matrix from code, not docs | P0-02–05 | Every row linked to loader/operator/tests |

## Phase P1 — Stable artifact and architecture contracts

| ID | Atomic task | Prerequisite | Acceptance evidence |
|---|---|---|---|
| P1-01 | Define immutable model manifest schema | P0-10 | Schema + valid/invalid fixtures |
| P1-02 | Define tokenizer/chat-template manifest fields | P1-01 | Hash and version validation tests |
| P1-03 | Define tensor descriptor schema (shape, type, block, offset, alignment) | P1-01 | Unit tests for malformed descriptors |
| P1-04 | Define architecture capability descriptor | P1-01 | Qwen4/LFM/Inkling/Ternary example manifests |
| P1-05 | Define cache/state ownership interface | P0-02 | State lifecycle and session isolation design |
| P1-06 | Define backend dispatch/fallback contract | P1-04 | Unsupported operator clean failure test |
| P1-07 | Define artifact compatibility validator | P1-01–06 | Reject mismatched model/tokenizer/quant fixtures |

## Phase P2 — GGUF and quantization foundation

| ID | Atomic task | Prerequisite | Acceptance evidence |
|---|---|---|---|
| P2-01 | Read GGUF spec and llama.cpp reader/quant traits at pinned revision | P1-03 | Reference notes with source paths |
| P2-02 | Inventory exact target GGUF files/revisions and hashes | P2-01 | Immutable manifest per file |
| P2-03 | Implement GGUF header/metadata parser only | P2-01 | Parser unit tests and malformed-file fuzz tests |
| P2-04 | Implement tensor directory/offset/alignment validation | P2-03 | Bounds, overlap, overflow and truncation tests |
| P2-05 | Implement per-tensor quant type registry | P2-04 | Exact type IDs, block sizes and unsupported diagnostics |
| P2-06 | Implement trusted CPU dequant reference for first target type | P2-05 | Numeric parity with llama.cpp/reference exporter |
| P2-07 | Add one GPU quant kernel behind feature gate | P2-06 | Kernel tests and quality report |
| P2-08 | Add model artifact loader for one supported architecture | P2-07 | Text-only reference parity |
| P2-09 | Decide direct mmap GGUF vs normalized internal container | P2-03–08 | ADR with size/load/complexity results |

## Phase Q — Qwen4 and Engram

| ID | Atomic task | Prerequisite | Acceptance evidence |
|---|---|---|---|
| Q-01 | Freeze Qwen4 model card, config, tokenizer and checkpoint revision | P1-01 | Immutable source manifest |
| Q-02 | Extract Qwen4 tensor inventory including Engram and MTP | Q-01 | Names/shapes/types/sizes CSV |
| Q-03 | Map Gated DeltaNet state and reference forward path | Q-02 | Architecture notes + reference traces |
| Q-04 | Map QSA/indexer and attention path | Q-02 | Operator/state map |
| Q-05 | Map MoE router/top-k/shared expert behavior | Q-02 | Reference outputs for routing |
| Q-06 | Map Engram hash/index, projections, gates and lookup semantics | Q-02 | Unit-level reference test vectors |
| Q-07 | Reproduce Qwen4 text-only logits with reference engine | Q-03–06 | Logit/KLD/parity report |
| Q-08 | Inventory official Engram BF16/Q8_0/Q5_1/IQ4_NL artifacts | Q-06 | File hashes and byte counts |
| Q-09 | Load native Engram sidecar without changing base weights | Q-07–08 | Independent load/swap tests |
| Q-10 | Compare Engram precision variants | Q-09 | Quality/latency/storage matrix |
| Q-11 | Implement mmap/host-resident Engram prototype | Q-09 | RSS/page-fault/lookup report |
| Q-12 | Implement bounded GPU hot-row cache | Q-11 | Cache telemetry and no semantic drift |
| Q-13 | Add asynchronous prefetch policy | Q-12 | Interleaved A/B throughput result |
| Q-14 | Add multi-process read-only backing store | Q-11 | Shared RSS and correctness test |
| Q-15 | Test multi-GPU per-device cache over host backing | Q-12–14 | Transfer/latency and aggregate report |
| Q-16 | Build Engram capacity-reduction simulator | Q-10 | Reproducible simulation, no production format |
| Q-17 | Prototype learned row remap / distillation | Q-16 | Held-out quality vs byte trade-off |
| Q-18 | Test mixed precision by frequency and importance | Q-10, telemetry | Ablation report |
| Q-19 | Add artifact manifest/compatibility validator | Q-08–18 | Reject mismatched artifacts |
| Q-20 | Add domain-specific table experiment | Q-17 | In-domain gain and out-of-domain regression report |

## Phase L — LFM2.5 performance and edge track

| ID | Atomic task | Prerequisite | Acceptance evidence |
|---|---|---|---|
| L-01 | Freeze LFM2.5 HF/GGUF revisions, tokenizer and sampling config | P1-01 | Immutable manifest |
| L-02 | Inventory all LFM2.5 tensors, quant types and file sizes | L-01, P2-05 | Tensor inventory |
| L-03 | Map short-convolution state and update equations | L-02 | Reference tests |
| L-04 | Map GQA blocks, KV layout and RoPE behavior | L-02 | Reference tests |
| L-05 | Map MoE top-4 routing and expert tensor layout | L-02 | Router parity tests |
| L-06 | Reproduce official Q8_0/Q4_K_M/QAD Q4_0 baselines in llama.cpp | L-01 | Logs, hashes, PPL and task results |
| L-07 | Add LFM tokenizer/template/sampling compatibility tests | L-01 | Golden prompt/token tests |
| L-08 | Build CPU reference forward for one LFM block | L-03–05 | Layer parity |
| L-09 | Implement first GPU short-convolution kernel | L-08 | Unit tests + profiler |
| L-10 | Implement GQA attention path | L-08 | Numerical parity and benchmark |
| L-11 | Implement grouped MoE expert execution | L-05, L-08 | Routing/weighted sum parity |
| L-12 | Integrate text-only target path | L-09–11 | End-to-end greedy/logit parity |
| L-13 | Profile quantization and memory placement | L-12 | Bottleneck report |
| L-14 | Optimize decode path for single stream | L-13 | Repeated end-to-end speed win |
| L-15 | Evaluate draft methods supported by reference stack | L-06, L-12 | Compatibility/acceptance report |
| L-16 | Evaluate small LFM2.5 model on ARM CPU | P1-04 | Device benchmark and quality |
| L-17 | Evaluate Android Adreno/Vulkan/QNN delegates | L-16 | Exact-device operator coverage report |

## Phase E — VIVERE and knowledge transfer

| ID | Atomic task | Prerequisite | Acceptance evidence |
|---|---|---|---|
| E-01 | Audit VIVERE current extraction schema and pipeline | None | Current code map; no assumptions from prior notes |
| E-02 | Define versioned claim/evidence export schema | E-01 | JSON schema and fixtures |
| E-03 | Add provenance/license/privacy validation | E-02 | Reject unsafe/unlicensed records |
| E-04 | Create Qwen3.8 teacher knowledge-probe dataset | Q-01, E-02 | Dataset hashes and split manifest |
| E-05 | Create Qwen4 target-aligned teacher signals | Q-07, E-04 | Tokenizer-aligned traces |
| E-06 | Train Qwen4-compatible Engram distillation prototype | Q-06, E-05 | Training manifest/checkpoint |
| E-07 | Compare native vs VIVERE vs Qwen3.8 teacher vs combined | E-06 | Held-out accuracy and regression report |
| E-08 | Prototype domain-specific auxiliary table | E-07 | Domain and OOD ablations |
| E-09 | Add incremental update/supersession research | E-02, E-07 | Correctness and provenance test |

## Phase S — Speculation, agent specialization and serving

| ID | Atomic task | Prerequisite | Acceptance evidence |
|---|---|---|---|
| S-01 | Audit current llama.cpp DFlash2/DSpark/MTP implementation at pinned commit | P0-05 | Algorithm and interface notes |
| S-02 | Validate draft-target/tokenizer compatibility for chosen model | Q-07 or L-12 or Inkling R19 | Nonzero stable acceptance |
| S-03 | Implement simple exact greedy verifier | S-02 | Bit-identical target-only output |
| S-04 | Implement correct sampling acceptance/residual path | S-03 | Distribution tests |
| S-05 | Add per-position acceptance and cost telemetry | S-03 | Trace output |
| S-06 | Benchmark MTP vs DFlash2 vs DSpark vs n-gram where supported | S-05 | End-to-end cost matrix |
| S-07 | Implement adaptive draft depth policy | S-06 | Held-out throughput win |
| S-08 | Capture VIVERE/agent traces for Pi-LoRA training | E-02, S-05 | Provenance-safe dataset |
| S-09 | Train/evaluate request-level Pi-LoRA adapter | S-08 | Held-out tool-use task results |
| S-10 | Add request-boundary adapter selection | S-09 | Correct cache invalidation and fallback |
| S-11 | Audit existing API admission/session semantics | P0-02 | Queue/session map |
| S-12 | Implement default single-request FIFO admission | S-11 | Queue/cancel/isolation tests |
| S-13 | Implement cooperative work graph prototype | P1-05, S-05 | Serial parity and worker sweep |
| S-14 | Tune cooperative workers/streams independently | S-13 | Repeatable best configuration |
| S-15 | Add optional multi-session scheduler | S-12 | Fairness/latency/aggregate throughput |
| S-16 | Integrate optional Amortyx routing contract | S-11 | Works with router absent |

## Phase M — Memory, ARM, multi-GPU and multi-machine

| ID | Atomic task | Prerequisite | Acceptance evidence |
|---|---|---|---|
| M-01 | Define unified memory budget model | P1-01, P1-05 | Budget report matches observed allocations |
| M-02 | Implement bounded expert residency and eviction | L-11 or Q-05 | No stale expert / output drift |
| M-03 | Implement prefetch telemetry and policy | M-02 | A/B result |
| M-04 | Build ARM64 CPU dispatch prototype | P1-06 | Correctness on ARM64 device |
| M-05 | Build Android small-model package | M-04, L-16 | Reproducible install/run |
| M-06 | Measure exact SM6475 QNN/Vulkan operator coverage | M-05 | Delegate coverage and fallback report |
| M-07 | Benchmark phone thermal/sustained throughput | M-05 | 10–30 minute sustained run, thermal/RSS logs |
| M-08 | Add same-node multi-GPU execution | M-01–03 | Net speed/memory benefit |
| M-09 | Add request-level multi-node distribution | M-08 | Failure and latency behavior |
| M-10 | Prototype cross-node model/expert parallelism | M-09 | Network-aware performance win |
| M-11 | Prototype remote Engram cache replication | Q-15, M-10 | No synchronous network lookup on critical path |

## Phase D — Documentation, packaging and product profiles

| ID | Atomic task | Prerequisite | Acceptance evidence |
|---|---|---|---|
| D-01 | Define model support badge/compatibility matrix | P0-10 | Matrix generated from tested manifests |
| D-02 | Define Speed/Balanced/Quality/Compact profiles | Q/L benchmarks | Each profile has hardware/quality limits |
| D-03 | Build reproducible benchmark CLI/output schema | P0-05 | CI fixture and run manifest |
| D-04 | Add model/Engram artifact manager | P1-07, Q-19 | Safe variant selection and hash validation |
| D-05 | Add one-command local server profile | S-12 | Clean install and health check |
| D-06 | Add OMP/Pi harness integration bundle | S-10, S-12 | Tool-call acceptance and recovery tests |
| D-07 | Update docs, examples and release notes | Completed feature tasks | Docs match code and test output |

## Critical path recommendation

1. P0 audit and local baseline.
2. P1 manifest/architecture contracts.
3. P2 GGUF parser and CPU dequant reference.
4. Select one first model vertical slice: LFM2.5 for speed/edge or Qwen4 for Engram differentiation.
5. Build correctness path before optimization.
6. Add Engram/VIVERE and speculation after target model execution is stable.
7. ARM/mobile after small-model CPU baseline and memory planning.
8. Multi-GPU/multi-machine last.

Do not execute all task groups in parallel. The register is a backlog; prerequisites and the selected product priority determine the active path.

## Phase I — Qwen4 recurrent-depth adaptation

All tasks begin todo. A recurrence profile is not complete merely because a wrapper can repeat layers.

| ID | Atomic task | Prerequisite | Acceptance evidence |
|---|---|---|---|
| I-01 | Audit public Qwen4 looped checkpoints, source repositories, exact revisions and licenses | None | Comparison matrix with topology, sidecar schema, license, benchmark environment and provenance |
| I-02 | Freeze Qwen4 base, tokenizer/template and looped checkpoint manifests | I-01, Q-01 | SHA256 manifests and compatibility record |
| I-03 | Reproduce native and looped Qwen4 reference baselines at T=0/1/2/3 | I-02 | Paired raw outputs, exact commands, task scores and latency/memory |
| I-04 | Trace prelude/core/coda, Gated DeltaNet state, QSA KV, MoE routing and PLE placement per pass | I-02 | Pass-indexed state diagram and reference trace fixtures |
| I-05 | Define loop-sidecar and effective-target manifest contract | I-04 | Schema rejects layer-map, tokenizer, adapter-order and state-contract mismatches |
| I-06 | Reproduce a training-free damped-loop baseline where architecture permits | I-02 | T=0/T=1/2 comparison; negative results retained |
| I-07 | Benchmark external reasoning vs internal T=1/2/3 vs hybrid | I-03 | Paired quality-matched task, wall-time and visible/internal token report |
| I-08 | Audit or train harness/task LoRA and freeze its artifact identity | P0/P1, I-02 | Reproducible harness target and immutable adapter manifest |
| I-09 | Train or validate loop adapter against the harness-specialized effective target | I-08 | Adapter-lineage proof, held-out metrics and compatibility tests |
| I-10 | Train/evaluate T=4 profile explicitly | I-09 | T=4-specific training/config manifest and held-out quality/latency result |
| I-11 | Test T=5 only if T=4 has a justified gain | I-10 | Evidence that T=5 improves a predeclared objective |
| I-12 | Calibrate minimum-depth task router on held-out tasks | I-07, I-09 | False-simple/overcompute/confidence calibration report |
| I-13 | Define safe per-request loop-count API/profile mapping | I-03, I-07 | Explicit T=0..N semantics, unsupported profile failure and client tests |
| I-14 | Investigate chunk-boundary depth changes and cache/state migration | I-13 | Correctness tests at explicit boundaries; otherwise document as unsupported |

## Phase X — adapter-aligned speculative model and hybrid drafting

| ID | Atomic task | Prerequisite | Acceptance evidence |
|---|---|---|---|
| X-01 | Define target/drafter compatibility manifest including base, adapters, loop T, quant and tokenizer | P1-01, I-05 | Valid/invalid golden manifests |
| X-02 | Add target-aligned per-token feature/logit capture for one target profile | Q-07 or validated Qwen4 reference, X-01 | Reproducible capture with exact token alignment and provenance |
| X-03 | Train generic draft baseline from unadapted Qwen4 | X-02 | Held-out acceptance and draft/verify timing |
| X-04 | Train aligned drafter from harness-adapted effective target | I-08, X-02 | Improvement over generic drafter on held-out acceptance or task throughput |
| X-05 | Train aligned drafter from loop-adapted target at fixed T | I-09, X-04 | T-specific manifest and acceptance/quality report |
| X-06 | Sweep draft lengths 1..12 for every selected target profile | X-03–05 | Acceptance by position, committed tokens/sec and end-to-end latency |
| X-07 | Compare CE/KL baseline with EAL and sampling-overlap objectives | X-04, X-06 | Controlled objective ablation and held-out benefit |
| X-08 | Define common proposal/refinement/selection/verification/scheduler interfaces | X-01 | Interface tests and target-verifier contract |
| X-09 | Integrate one compatible DFlash2 path behind a feature gate | X-08 | Exact greedy/sampling correctness and end-to-end report |
| X-10 | Evaluate EAGLE-3, native MTP, DSpark and XPress independently | X-08 | Per-method compatibility, acceptance and cost report |
| X-11 | Evaluate n-gram/prompt lookup as no-weight proposal source | X-08 | Workload hit rate and end-to-end A/B |
| X-12 | Prototype runtime candidate fusion/tree verification | X-09–11 | Better committed tokens per second than strongest isolated method, same target semantics |
| X-13 | Evaluate loop-depth-conditioned shared drafter vs separate per-T drafters | X-05 | No unacceptable cross-depth acceptance regression |
| X-14 | Add target-aligned drafter profile routing | X-06, A-05 | Route decision is calibrated, explainable and faster than fixed best policy |

## Phase A — Adaptive Inference Controller and retrieval routing

| ID | Atomic task | Prerequisite | Acceptance evidence |
|---|---|---|---|
| A-01 | Define versioned AIC decision/result schema and policy trace | P1-04 | Typed Exact/Retrieve/Model/Escalate/Refuse fixtures |
| A-02 | Audit OpenCodifier rules, deterministic operations and false-positive behavior | None | Supported/unsupported operation list and gold set |
| A-03 | Run OpenCodifier in shadow mode against target execution | A-02 | False-bypass and quality-loss report |
| A-04 | Implement exact cache/schema/arithmetic/tool-routing benchmark harness | A-01 | Deterministic parity and compute-avoided measurement |
| A-05 | Train/calibrate low-cost task complexity classifier and heuristic baseline | I-07, A-02 | Calibration, confusion matrix and false-simple rate |
| A-06 | Route to minimum validated loop depth and compatible drafter | I-12, X-14 | Held-out quality floor with lower cost than fixed high-depth policy |
| A-07 | Add verifier-driven escalation at request boundaries | A-06 | Failed outputs escalate safely; no cache/state corruption |
| A-08 | Benchmark metadata/BM25/IVF/HNSW/DiskANN against exact search for VIVERE store | E-01, A-01 | Recall/precision, p50/p95/p99, memory and evidence-quality report |
| A-09 | Keep native Engram direct row addressing separate from semantic vector search | Q-06, A-08 | Reference parity for direct lookups; no ANN added to the direct path |
| A-10 | Add privacy-safe controller telemetry and offline policy calibration | A-03–09 | No raw prompt logging by default; replayable decision manifests |

## Phase C — Compact latent reasoning and explanation artifacts

This phase optimizes the internal representation of reasoning, not just the wording of generated scratchpads. Keep representation, recurrence depth, external thinking and user-facing explanation as separate policy dimensions.

| ID | Atomic task | Prerequisite | Acceptance evidence |
|---|---|---|---|
| C-01 | Audit Coconut, CoLaR, Latent Thought Flow, SPOT and DLR papers/code/artifacts | None | Method matrix: representation, training, decode path, code/license, hardware and reproducibility |
| C-02 | Build verbose CoT, Caveman-like compressed text and typed-state baselines | I-03, E-01 | Same tasks/answers with tokenizer counts, quality, interpretation cost and wall time |
| C-03 | Reproduce one open compact-latent method on a small compatible model | C-01 | Reproducible training/inference and held-out benchmark |
| C-04 | Inspect Qwen4 loop sidecar workspace as a latent computation substrate | I-04 | Tensor/state map and hypothesis separating cross-pass mixing from latent compression |
| C-05 | Prototype fixed-size or low-rank compact workspace for looped Qwen4 | C-04 | Workspace ablation, memory/bandwidth and quality report |
| C-06 | Prototype variable-rate latent compression or learned pause/code tokens | C-03, C-05 | Compression-rate vs task-success/latency curve |
| C-07 | Add compact typed intermediate state for selected math/code/tool tasks | C-02 | Exact schema/parser/verifier and task-quality parity |
| C-08 | Add causal latent-use interventions (delete, zero, shuffle, replace) | C-03–07 | Evidence that learned latent state causally contributes to successful outputs |
| C-09 | Train compact reasoning with task correctness, teacher alignment and measured compute penalty | C-03–08 | Quality-constrained reduction in successful-task latency; no hidden regression |
| C-10 | Evaluate compact reasoning across loop depths T=0..N | C-05–09, I-03 | Matched task matrix; optimal representation/depth per task family |

## Phase E2 — User-facing explanation and trace artifacts

| ID | Atomic task | Prerequisite | Acceptance evidence |
|---|---|---|---|
| E2-01 | Define decision/audit artifact schema separate from hidden activations | A-01 | Versioned schema for route, assumptions, sources, tools, checks and result |
| E2-02 | Build concise explanation renderer from verifiable artifacts | E2-01 | Summary has evidence-linked claims; no fabricated process trace |
| E2-03 | Add `none`, `summary`, `detailed` explanation policy | E2-02 | Output-mode tests; no change to internal loop/compute policy |
| E2-04 | Measure explanation generation overhead | E2-02 | Latency/tokens compared with verbose reasoning trace |
| E2-05 | Validate explanation faithfulness against tool logs, evidence and verifier outcomes | E2-02 | No unsupported claims; omissions/uncertainty surfaced |

## Phase A additions — dynamic reasoning and representation policy

| ID | Atomic task | Prerequisite | Acceptance evidence |
|---|---|---|---|
| A-11 | Add separate policy fields for thinking mode, loop count and reasoning representation | A-01, I-13, C-05 | Compatibility validation; no conflated controls |
| A-12 | Build per-task minimum-compute labels from fixed T/representation sweeps | I-07, C-10 | Oracle-minimum profile table on train/validation splits |
| A-13 | Train/calibrate route policy for model, adapter profile, T, compact representation and draft method | A-05, A-12, X-14 | Held-out calibration and lower successful-task cost |
| A-14 | Test verifier-driven escalation from low to higher internal depth | A-06, A-07, I-14 | Correct continuation or safe restart; no state/cache corruption |
| A-15 | Compare workload-weighted auto policy against fixed high/XHigh and fixed medium | A-13 | Quality floor and wall-time/task-throughput result including retries |



## Phase W — Cooperative single-stream scheduling and throughput research

These tasks research and validate the systems mechanism. Existing R23/R35/R36 remain the primary runtime roadmap items; W tasks must not duplicate or silently mark those tasks complete.

| ID | Atomic task | Prerequisite | Acceptance evidence |
|---|---|---|---|
| W-01 | Complete prior-art/novelty matrix for single-stream inference scheduling, PaPaSpec, SpecStream, MoE and operator parallelism | None | Primary papers/code/revisions, exact overlap and a defensible contribution boundary |
| W-02 | Freeze per-machine topology and resource manifests | P0-01, P0-07 | CPU topology/affinity, GPU/driver, RAM/VRAM, bandwidth, power/thermal and software manifest for each device |
| W-03 | Define performance taxonomy and preregister hypotheses | W-01, W-02 | Explicit definitions for single-stream committed tok/s, p50/p95 ITL, TTFT, sessions/s and successful tasks/s |
| W-04 | Instrument a serial per-phase/per-operator critical-path trace | R23, P0-02 | Reproducible timestamps, queue waits, copies, launches, sync and resource utilization |
| W-05 | Annotate the execution dependency graph and state ownership | W-04, P1-05 | DAG with dependency, resource, target-priority and commit/rollback labels |
| W-06 | Sweep host CPU thread counts and affinity independently | W-02, W-04 | Paired single-request baseline with thread placement, scaling efficiency, thermal and variance data |
| W-07 | Sweep cooperative work width and GPU stream/transfer overlap independently | W-04, W-05 | Separate curves; no conflation with independent request concurrency |
| W-08 | Compare independent MoE expert branches with grouped expert execution | W-05, supported MoE reference | Exact routing/reduction parity and end-to-end timing with launch/transfer costs |
| W-09 | Prototype dependency-aware cooperative scheduler behind a feature gate | W-05, R35 | Serial-equivalent committed output, canonical state ownership, cancellation and rollback tests |
| W-10 | Prototype phase-aware elastic WorkerPolicy | W-06–09, R36 | Held-out schedule beats or matches best static profile without regressions; decision trace retained |
| W-11 | Add target-priority scheduling for compatible draft/verify/transfer overlap | W-07, X-08 | Exact verifier semantics and end-to-end gain over sequential and strongest compatible published baseline |
| W-12 | Integrate request-level T/K/R and speculation plans with phase-level resource schedule | I-07, C-10, A-13, W-10, X-06 | Joint-plan trace and paired independent-vs-joint ablation |
| W-13 | Run quality-matched single-request benchmark matrix | W-03, W-09–12 | Correctness/quality, committed tok/s, p50/p95 ITL, TTFT and full successful-task wall time |
| W-14 | Evaluate hardware transfer on DEVONE and the dual-V100 server separately | W-13 | Per-device result and hardware-specific limits; no pooled headline statistic |
| W-15 | Measure energy, memory, thermal behavior and resource contention | W-13, W-14 | Energy/successful task, peak memory, throttling and interference report |
| W-16 | Package raw traces, scripts, configs and reproducibility manifest | W-13–15 | Clean replay instructions and immutable artifact hashes |

## Phase PUB — Research paper readiness

| ID | Atomic task | Prerequisite | Acceptance evidence |
|---|---|---|---|
| PUB-01 | Freeze paper hypotheses, primary outcomes and quality margins before held-out evaluation | W-01, W-03 | Timestamped experiment protocol and declared exclusion rules |
| PUB-02 | Complete related-work and novelty review against nearest published methods | W-01 | Claim-to-prior-art matrix with exact sources and revised novelty language |
| PUB-03 | Define dataset, licence, split, evaluator and statistical protocol | PUB-01 | Reproducible dataset manifest, disjoint splits and confidence-interval procedure |
| PUB-04 | Assemble paper artifact bundle from accepted experiments | W-16, PUB-03 | Publicly releasable code/config/manifest/results; no weights or private data unless licensed |
| PUB-05 | Conduct independent clean reproduction | PUB-04 | Second run or second machine reproduces the headline result within a predeclared tolerance |
| PUB-06 | Audit every manuscript claim against raw evidence and limitations | PUB-02, PUB-05 | Claim-to-evidence ledger; remove unsupported novelty, speedup and generalization statements |


## Phase QX — Sensitivity-aware quantization, expert pruning and domain profiles

These tasks research Radiance IQ4.3R-RCO and the Mubit CodeSec-REAP-25pct listing. Treat the RCO container and Mubit checkpoint as runtime-specific until their exact formats, hashes and configs have been inspected.

| ID | Atomic task | Prerequisite | Acceptance evidence |
|---|---|---|---|
| QX-01 | Audit Radiance .rad container, recipe and per-tensor quant contracts | P0-03, P0-04 | Format/component inventory; decoder/kernel requirements and unsupported types |
| QX-02 | Build calibration harness for per-layer/per-expert Gram/Hessian sensitivity | QX-01, P0-05 | Reproducible activation statistics and sensitivity ranking |
| QX-03 | Compare uniform and sensitivity-aware mixed-bit quantization at equal bpw | QX-02, P2-06 | Held-out KL, top-1, PPL and task-quality report |
| QX-04 | Prototype bit-budget allocation using knapsack/DP | QX-02, QX-03 | Same average bit budget with improved held-out distortion or documented no-win |
| QX-05 | Evaluate FWHT/rotated quantization on selected matrix families | QX-02, QX-03 | Numerical parity/tolerance, kernel cost and end-to-end report |
| QX-06 | Define mixed-precision artifact manifest and decoder dispatch contract | P1-01–07, QX-01 | Valid/invalid fixtures; mismatched kernel formats fail safely |
| QX-07 | Prototype host-resident PLE with sparse-row batching and prefetch | Q-06, QX-02 | Lookup p50/p95, bandwidth, page faults, cache hit-rate and task quality |
| QX-08 | Evaluate target-matched quantized DFlash2 drafter | X-01, X-02, QX-06 | Exact verifier tests, per-position acceptance, committed tok/s and memory report |
| QX-09 | Retrieve and audit exact Mubit CodeSec-REAP card/config/file manifest | P0-03, QX-01 | Immutable revision and hashes; base, expert count, sparsity scope, datasets, license and changed tensors verified |
| QX-10 | Reproduce baseline REAP on a supported MoE reference | QX-09, P0-05 | Pinned code commit, calibration manifest and repeatable pruning report |
| QX-11 | Add domain-stratified calibration and per-task saliency reports | QX-10 | Per-layer/per-domain expert scores and domain coverage report |
| QX-12 | Compare REAP, HOPE and RAZOR at matched 25% sparsity | QX-10, QX-11 | Held-out quality, memory, router replacement and end-to-end report |
| QX-13 | Evaluate CodeSec-Pairs and defensive code-security task mix | QX-11 | CWE-specific vulnerability rate, functional correctness and general-capability regression report |
| QX-14 | Compare global, domain-weighted and separate CodeSec expert profiles | QX-11–13 | Same storage budget; security and general quality Pareto curves |
| QX-15 | Combine expert pruning with RCO-style mixed-bit quantization | QX-03, QX-12 | Equal-memory comparison with isolated pruning/quantization baselines |
| QX-16 | Evaluate pruned target + loop adapter and pruned target + DFlash2 | QX-12, I-16, X-08 | Exact target compatibility, cache/rollback correctness and committed tok/s |
| QX-17 | Measure pruning memory savings against KV/context/worker headroom | QX-12, QX-15 | Measured memory, context, concurrency, TTFT and decode report |

## Phase I additions — alternative Qwen4 loop adapter

| ID | Atomic task | Prerequisite | Acceptance evidence |
|---|---|---|---|
| I-15 | Compare Halofx 8-layer and sliderforthewin 16-layer loop architectures | I-01, I-04 | Layer/window/mixer/rank/exit/state compatibility matrix |
| I-16 | Define per-pass GDN, QSA KV and indexer-cache ownership | I-04, I-05 | State-lifecycle diagram, cache-size accounting and isolation tests |
| I-17 | Reproduce Halofx stock/T=2/T=3 pilot on its pinned BF16 base and vLLM build | I-15, I-16 | Immutable revisions, per-task outputs, correctness and latency traces |
| I-18 | Train and compare distinct T=2 and T=3 adapter profiles | I-17 | Separate training manifests and held-out quality/latency curves |
| I-19 | Test state isolation, cancellation, rollback, prefix cache and batched sessions | I-16, I-17 | No cross-pass/session leakage; exact replay and interruption tests |
| I-20 | Ablate rank, carry, mixer placement and exit gate | I-18 | Component-wise quality/latency/memory contribution |
| I-21 | Integrate speculation only after loop-cache contract is proven | I-16, I-19, X-08 | Exact greedy/sampling semantics and end-to-end benefit over non-speculative looped target |


## Phase AD — Domain-specialized adapters, portfolio management and logical routing

This phase extends the existing S-09/S-10 Pi-LoRA/request-boundary selection pilot into a **shared-base multi-domain adapter portfolio**; reuse that adapter-selection seam rather than building a duplicate loader. I-08/I-09 cover harness/task specialization against recurrent targets, X covers target-aligned drafting, and QX covers base pruning/quantization. Prefer existing public artifacts and recipes before training from scratch. Every task begins as todo.

| ID | Atomic task | Prerequisite | Acceptance evidence |
|---|---|---|---|
| AD-01 | Inventory public Qwen4-compatible HF adapters, domain checkpoints, datasets, recipes and implementations | P0-03, Q-01 | Repository/revision/file hashes, exact base lineage, license and compatibility ledger; incompatible candidates explicitly rejected |
| AD-02 | Define immutable adapter manifest and compatibility validator | P1-01–07, AD-01 | Schema covers base/tokenizer, target modules/shapes, rank/scale/dtype, MoE layout, hashes/license, dataset lineage and effective-target transforms; invalid fixtures rejected |
| AD-03 | Define domain/OOD evaluation and quality-cost benchmark protocol | P0-05, AD-02 | Frozen task splits, leakage checks, general-regression suite, quality margins, latency budgets and raw-result schema |
| AD-04 | Reproduce a small public Qwen4 adapter (initial candidate: multilingual-fix) against its exact base revision on a compatible reference stack | AD-01–03, Q-07 | Hash-verified base/adapter loading, paired language-specific and general capability results, adapter overhead and cache identity checks; llm.asm port remains a separate support gate |
| AD-05 | Audit and reproduce the official Qwen4 TRL cyber-defense recipe or a smaller public specialist recipe | AD-01–03, Q-07 | Pinned code/data/config, license audit, train/eval split, checkpoint-selection curve and defensive task results; no reliance on tiny publisher pilots alone |
| AD-06 | Rank initial adapter domains using actual task/failure distribution | AD-03 | Small prioritized portfolio with workload frequency, failure cost, data availability and acceptance tasks |
| AD-07 | Select/reuse the first domain specialist; train SFT/QLoRA or verifiable-reward adapter only if public artifacts are insufficient | AD-04–06 | Base vs public vs trained specialist comparison, held-out task lift, general regression and full training manifest |
| AD-08 | Build a shadow request-level router with heuristic and lightweight classifier baselines | AD-03, AD-06 | Route confusion/calibration, false-specialist rate, confidence fallback and no prompt-logging-by-default checks |
| AD-09 | Extend S-10 selection into typed logical domain-profile aliases and request policy metadata | AD-02, AD-08, S-10 | Aliases resolve to one shared base plus a pinned adapter profile; explicit base fallback; API/config tests; no duplicate loader path |
| AD-10 | Extend the existing adapter path with portfolio residency, eviction, concurrency and effective-target cache isolation | AD-02, AD-09, S-10, P1-05 | No base-model reload for adapter switch; safe in-flight behavior; KV/prefix cache cannot cross adapter identities without proof |
| AD-11 | Compare independent domain specialists with one jointly trained multi-domain LoRA | AD-03, AD-06, AD-07 | Matched training budget and data controls; domain and OOD quality/cost Pareto report |
| AD-12 | Compare offline adapter composition/merge methods (weighted/linear, concat, SVD, TIES, DARE/TIES) | AD-02, AD-07, AD-11 | Immutable source adapters; exact merge recipe; rank/size/kernel cost and per-domain interference report |
| AD-13 | Test adapter compatibility/order against quantized and REAP/HOPE-pruned base variants | AD-02, QX-03, QX-12 | Shape/lineage checks and merge-then-quantize vs quantize-then-adapt vs prune-then-adapt quality/memory/latency ablations |
| AD-14 | Compare outer-agent task decomposition with same-sequence multi-adapter composition for mixed-domain tasks | AD-08–12 | Tool/task correctness, total successful-task time, handoff/context cost and adapter-switch/cache correctness |
| AD-15 | Prototype token/layer-level LoRA mixture routing only if request-level routing has measured residual failures | AD-08–14 | MoLoRA/LD-MoLE prior-art comparison; net quality-cost win after router, gather, memory and kernel overhead |
| AD-16 | Evaluate domain LoRA + recurrent loop sidecar compatibility | AD-02, I-15–I-21 | Layer/target-map compatibility, per-pass state correctness and matched quality/latency/memory ablation |
| AD-17 | Integrate adapter profile identity into AIC routing and the X effective-target/drafter manifest | AD-02, AD-09, A-01, X-01 | Decision traces and target/drafter compatibility fixtures include adapter IDs, hashes, scales and order; no duplicate speculation task |

### AD execution order

1. AD-01..AD-04: public-artifact inventory, manifests, evaluation protocol and one low-cost adapter reproduction.
2. AD-05..AD-07: reuse a specialist recipe or train only the first justified domain adapter.
3. AD-08..AD-10: shadow router, logical aliases, request-boundary selection and cache safety.
4. AD-11..AD-14: decide between specialists, joint training, merging and task decomposition.
5. AD-15..AD-17: advanced token routing and interactions with recurrence/AIC/speculation, only after earlier gates pass.

A public adapter is not a supported llm.asm feature until its exact base/tensor compatibility, runtime loader, correctness, task quality and performance have passed. Keep all new tasks todo until their evidence is committed.


## Phase QX additions — APEX/GPTQ allocation and ternary methods

These extend QX-01..QX-17. APEX paper names refer to different works; keep the quantization, RL and speculative-control papers separate.

| ID | Atomic task | Prerequisite | Acceptance evidence |
|---|---|---|---|
| QX-18 | Build APEX-style MoE tensor-role and layer-sensitivity report for one frozen target | P0-03, P0-04, QX-02 | Per-tensor role map, activation/sensitivity statistics and protected-layer sweep; no Qwen3.5 boundary assumed for Qwen4 |
| QX-19 | Compare GPTQ/GPTQModel activation-order and group-aware variants against AWQ/AutoRound at matched bpw | QX-02, QX-06 | Exact format/shape manifest, disjoint held-out KL/task results and runtime decode/packing costs |
| QX-20 | Implement offline RCO-style bit-budget allocator over measured tensor distortion curves | QX-03, QX-04, QX-18, QX-19 | Equal-bpw comparison of uniform, APEX-style, RCO-style and combined allocations; reproducible DP/knapsack output |
| QX-21 | Reproduce CAT-Q and RoleQ on a small compatible model before MoE scaling | P2-06, QX-06 | Conversion cost, format manifest, kernel support, quality and speed vs existing ternary baselines |
| QX-22 | Audit TRQ and resolve exact intended TRIQ source | QX-21 | Primary source/repository and license pinned; no implementation until the exact LLM quantization method is identified |
| QX-23 | Inspect LiteRT Quantizer algorithm registry including OCTAV and dequantized-weight recovery | LT-01 | Exact algorithm modules, supported ops/formats, algorithm contract and a keep/adapt/defer decision; no inference claim from registry names alone |
| QX-24 | Compare MoE-APEX adaptive precision expert offload with exact-prefetch APEX and existing residency policies | M-02, M-03, QX-18 | Expert miss traces, precision-substitution quality, transfer overlap and end-to-end latency; exact and approximate modes reported separately |

## Phase RL — Domain-adapter SFT and reinforcement learning

Tasks compare reuse, supervised adaptation and RL under one frozen evaluation contract. Use verifiable rewards wherever possible. All tasks begin todo.

| ID | Atomic task | Prerequisite | Acceptance evidence |
|---|---|---|---|
| RL-01 | Freeze one prioritized domain task suite, base baseline, verifier and general/OOD regression set | AD-03, Q-01 or selected supported base | Versioned tasks/splits, verifier precision/recall and baseline failure taxonomy |
| RL-02 | Audit public domain datasets, adapters and training recipes for provenance/license/leakage | AD-01, RL-01 | Immutable source/revision/hash ledger and accepted/rejected decisions |
| RL-03 | Reproduce the best compatible public adapter or official Qwen4 domain recipe on a reference stack | RL-02, Q-07 | Paired base/adapter held-out task and OOD results plus exact training/config manifest |
| RL-04 | Compare SFT/QLoRA target-module/rank/data choices for one justified domain gap | RL-01–03 | Matched training budget, domain success, OOD regression, adapter size and runtime overhead |
| RL-05 | Implement typed verifiers and decomposed reward components for one domain | RL-01 | Verifier tests, false-positive/false-negative report, reward-hacking fixtures and bounded components |
| RL-06 | Reproduce a small GRPO LoRA run using the domain verifier | RL-04, RL-05 | Stable training trace, held-out task improvement and GPU/memory/rollout cost |
| RL-07 | Compare DPO/PPO/GRPO selection where dataset and reward conditions justify them | RL-05, RL-06 | Method-selection rationale and matched task-quality/training-cost comparison |
| RL-08 | Compare DAPO, Dr.GRPO and GSPO only against observed GRPO failure modes | RL-06, RL-07 | Paired ablations for length bias, group degeneracy, MoE stability and successful-task quality |
| RL-09 | Prototype APEX off-policy/on-policy distribution-alignment gate for external examples | RL-02, RL-06 | Filter calibration, held-out performance vs pure SFT and SFT→GRPO, data-retention and shift report |
| RL-10 | Add reward-hacking, contamination, checkpoint-selection and regression audit | RL-03–09 | Red-team verifier results, disjoint split proof, checkpoint decision and reproducible report |

## Phase LT — LiteRT / LiteRT-LM source audit and comparison

LiteRT is a reference runtime, not a dependency commitment. Keep LiteRT core and LiteRT-LM source analysis separate.

| ID | Atomic task | Prerequisite | Acceptance evidence |
|---|---|---|---|
| LT-01 | Pin LiteRT/LiteRT-LM commits, release versions, model bundle and license requirements | None | Immutable source/version manifest and dependency/license ledger |
| LT-02 | Trace LiteRT-LM MoE active-expert dispatch, prefill/decode weight sharing and disk cache | LT-01 | File/symbol map, memory lifecycle, cache key/eviction and startup trace |
| LT-03 | Trace fused hybrid-model GPU kernels for Qwen3.5/LFM2.5 | LT-01 | Operation fusion map, launch count, shapes, backend guards and relevant portable patterns |
| LT-04 | Trace dynamic LoRA export, reserved signatures, per-conversation config and adapter buffer contract | LT-01, AD-02 | Exact supported targets/ranks/layout, prefill/decode slots, concurrency/cache behavior and FunctionGemma scope |
| LT-05 | Trace MTP draft/verifier flow and all exactness/lenience constraints | LT-01, X-08 | Greedy/sampling semantics, drafter load lifecycle, backend/model limitations and no-nonzero-lenience rule |
| LT-06 | Inspect CompiledModel, TensorBuffer, RunAsync, events/fences and backend/compiler plugins | LT-01 | API ownership/threading/lifetime summary and potential llm.asm CPU/GPU staging lessons |
| LT-07 | Benchmark a smaller supported LiteRT-LM model on DEVONE against an existing runtime | LT-01, P0-07 | Pinned model/runtime, TTFT, prefill/decode, memory, startup, power and exactness; no Qwen4 35B extrapolation |
| LT-08 | Test LiteRT CPU/GPU delegates on the exact Android handset and verify SoC/NPU support | LT-01, M-05 | Device/driver/operator coverage, QNN support verdict, sustained throughput and thermal/RSS trace |
| LT-09 | Prototype one measured LiteRT-inspired idea in a separate llm.asm feature gate | LT-02–06, P0/P1 baseline | Exact parity plus isolated end-to-end improvement; no external runtime dependency added |
| LT-10 | Produce adopt/adapt/defer report and upstream attribution/license audit | LT-02–09 | Reviewed decision matrix; any copied code has compatible license and preserved notices |

## Phase X additions — speculation across adapter profiles

These extend X-01..X-14. They explicitly test whether adapters require dedicated drafters; separate full drafter models are not the default.

| ID | Atomic task | Prerequisite | Acceptance evidence |
|---|---|---|---|
| X-15 | Build base-only and adapter-effective-target speculative baseline matrix | AD-04, X-01–06 | Target-only/shared-drafter/no-speculation arms on each selected adapter profile, with exact target semantics |
| X-16 | Measure one base-trained shared drafter across multiple adapter targets | X-15 | Acceptance by adapter and position, total draft/verify cost, committed throughput and task quality |
| X-17 | Train a shared drafter conditioned on adapter/profile identity | X-16 | Held-out improvement over unconditioned shared drafter without quality/correctness regression |
| X-18 | Evaluate small profile-specific drafter head/LoRA update only for underperforming profiles | X-16, X-17 | Measured incremental benefit and memory/latency cost vs shared conditioned drafter |
| X-19 | Compare APEX-style online selection among shared drafter, n-gram and no speculation with adaptive draft depth | X-15–18 | Controller beats strongest fixed policy on held-out successful-task wall time; exact verifier retained |

