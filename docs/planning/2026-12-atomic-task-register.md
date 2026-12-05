# Atomic task register — llm.asm platform research

**Status convention:** `todo`, `doing`, `blocked`, `done`, `dropped`. All new tasks begin `todo`. A task is `done` only when its acceptance evidence is attached and docs/status are updated.

## Execution rules

- One task = one independently reviewable deliverable, normally 0.5–2 days; split larger tasks.
- Every task records prerequisites, files touched, exact tests, output artifacts and acceptance.
- No model support claim from parser-only success.
- Preserve R1–R37 from the existing roadmap; IDs below use P/Q/L/E/M to avoid collisions.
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
