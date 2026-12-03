# Inkling CPU/GPU quantization, hybrid execution, and autotuning plan

**Date:** 2026-12-03  
**Branch:** `planning/inkling-cpu-quant-hybrid-autotune`  
**Status:** Proposed engineering plan. Tasks remain unimplemented until their acceptance gates pass.

## Objective

Extend the user's PTX CUDA fork of `llm.asm` into a measured, model-aware inference platform that can explore CPU, GPU, and optional hybrid execution for Inkling 2 Mini. Prioritize a reliable Linux process workflow, quantization coverage, repeatable benchmarks, and automatic hardware/model autotuning.

The immediate goal is not to claim a particular tokens/sec target. It is to establish a trustworthy measurement system and identify the best quality/performance/memory point on the user's hardware.

## Non-goals for the first milestone

- Rewriting the entire engine or abandoning its NASM/PTX design.
- Requiring bare-metal boot, a custom OS, or privileged kernel access.
- Claiming general GGUF support before format and tensor coverage are tested.
- Enabling CPU/GPU hybrid scheduling by default before it beats the best single-device path.
- Treating CPU thread count and GPU concurrency as one parameter.
- Trading away adapter behavior or model quality silently.
- Integrating Amortyx or an OMP distribution into the inference core. They can consume a stable API later.

## Working architecture

Keep the existing Linux CPU and PTX GPU backends distinct behind a small execution interface. Add common model metadata, benchmark, profile, and scheduler layers incrementally.

- **Model ingestion:** GGUF metadata/tensor inventory, tokenizer, architecture validation, adapter manifest, quantization inventory.
- **CPU backend:** existing NASM Linux executable, then selected Q4/Q5/Q6 kernel ports and tests.
- **GPU backend:** existing PTX path, initially preserve Q8 and ternary paths; add new formats only with kernel-level and end-to-end tests.
- **Hybrid coordinator:** optional CPU/GPU work placement, expert residency/staging, bounded queues and synchronization.
- **Autotuner:** deterministic discovery, calibration, constrained search, quality gates, persistent profiles and runtime adaptation.
- **Control surface:** CLI/config first; local dashboard and sliders after the configuration schema stabilizes.
- **Compatibility API:** retain/extend OpenAI-compatible serving only after execution semantics and resource isolation are stable.

## Phased task plan

### Phase 0 — Establish repository and model truth

| ID | Atomic task | Acceptance |
|---|---|---|
| P0.1 | Record fork parent, upstream remotes/commits, current main SHA, CUDA backend capabilities and Linux CPU capabilities | Reproducible source/branch manifest committed |
| P0.2 | Build CPU and GPU targets on the intended Linux host; record exact compiler/toolchain and driver | Both builds succeed or blockers are isolated |
| P0.3 | Run existing unit, parity, server and regression tests before changes | Baseline report includes pass/fail and known failures |
| P0.4 | Pin exact Inkling model, Pi-adapted GGUF and candidate quant revisions by commit/file hash | Immutable model manifest |
| P0.5 | Inspect GGUF metadata and enumerate every tensor name, shape, type ID, offset and byte size | Machine-readable inventory matches an independent GGUF reader |
| P0.6 | Verify tokenizer/chat template, architecture config, expert routing and loop/pass semantics | Architecture note cites exact metadata/source files |
| P0.7 | Inventory Pi adapter tensors and required precision | Adapter manifest and loadability decision |

### Phase 1 — Reproducible CPU quantization baseline

| ID | Atomic task | Acceptance |
|---|---|---|
| P1.1 | Build and benchmark existing CPU Q8 path on the target host | Repeatable prefill/decode baseline |
| P1.2 | Inspect upstream Q4_0/Q4_K implementation at a pinned commit | Porting note identifies format, kernel, exporter and tests |
| P1.3 | Add isolated Q4_0 quantization/dequantization unit tests | Packed values and scales match independent reference |
| P1.4 | Port Q4_0 CPU matmul kernel behind explicit dispatch | Kernel tests pass across shapes, tails and row partitions |
| P1.5 | Extend exporter/container format with a new version or compatible tagged layout | Old Q8 files remain readable; malformed/unsupported files fail closed |
| P1.6 | Add mixed Q4/Q8 per-tensor policy and explicit manifest | Every tensor's actual storage type is inspectable |
| P1.7 | Add Q4_K only after Q4_0 correctness and performance are established | Reference parity and benchmark report |
| P1.8 | Add Q5/Q6 candidates only where the format/kernel investment is justified | Quality/performance Pareto data, not format-count vanity |
| P1.9 | Add quantization quality harness against BF16/F16 reference | Logit error, cosine/KL where meaningful, perplexity and task checks |
| P1.10 | Compare single-thread, multi-thread, pinned and unpinned CPU execution | Thread scaling curves and saturation point recorded |

### Phase 2 — GPU quantization and model execution

| ID | Atomic task | Acceptance |
|---|---|---|
| P2.1 | Document current PTX tensor formats and unsupported types | Capability matrix is exact and tested |
| P2.2 | Profile GPU Q8 weight traffic, occupancy, register pressure and VRAM | Kernel and end-to-end baselines captured |
| P2.3 | Prototype Q4 GPU unpack/dot kernel independently of model loader | NumPy/reference tests pass |
| P2.4 | Add Q4 model loading only after tensor layout and kernel are validated | Q4 GPU output matches reference within declared tolerances |
| P2.5 | Compare Q4/Q8 mixed layouts and hot/cold expert placement | VRAM, transfer, latency and quality reported |
| P2.6 | Retain existing Q8 and ternary paths as regression controls | No regression in supported models |

### Phase 3 — CPU/GPU hybrid execution (opt-in experimental)

| ID | Atomic task | Acceptance |
|---|---|---|
| P3.1 | Define backend work-item and buffer ownership contracts | No implicit shared mutable activation state |
| P3.2 | Add CPU/GPU resource telemetry and transfer timing | Per-request device timeline available |
| P3.3 | Implement CPU fallback as a separate selectable backend | Deterministic CPU-only reference remains functional |
| P3.4 | Implement expert residency/staging with bounded cache | No duplicate loads, correct eviction and clean OOM behavior |
| P3.5 | Prototype one narrowly scoped CPU/GPU expert split | Correct output and measured transfer/sync cost |
| P3.6 | Add scheduler policies: GPU-first, CPU-assist, balanced, manual pinning | Policies are explicit, reproducible and reversible |
| P3.7 | Benchmark hybrid against CPU-only and GPU-only at multiple concurrency levels | Hybrid is enabled only for workloads with repeatable end-to-end wins |
| P3.8 | Add failure handling and backpressure | Device failure or memory pressure cannot corrupt session state |

### Phase 4 — First-run autotuning and persistent optimization profiles

Autotune must run on first launch, but it must not block basic usability behind an exhaustive search. Run a short calibration before serving, then continue optional deeper optimization in the background.

| ID | Atomic task | Acceptance |
|---|---|---|
| P4.1 | Discover CPU ISA/topology, affinity/cgroup limits, RAM/NUMA, GPU model/compute capability/VRAM, driver and backend versions | Stable hardware fingerprint |
| P4.2 | Inspect model architecture, tensor types, quantization, adapter and context constraints | Model fingerprint and capability report |
| P4.3 | Run a short safe baseline calibration | Initial usable profile produced within a documented time budget |
| P4.4 | Implement staged search over CPU threads, sequences, batch sizes, KV formats, expert residency and supported quant choices | Search is bounded and never explores invalid configurations |
| P4.5 | Keep sequence concurrency separate from CPU worker count | Independent scaling curves |
| P4.6 | Add optional CPU/GPU scheduling experiments behind opt-in flag | Hybrid experiments cannot destabilize default serving |
| P4.7 | Add DFlash2 experiments after target/draft compatibility is established | Draft length/quant sweeps include net throughput and acceptance metrics |
| P4.8 | Persist measurements, winning profile, alternatives, confidence and provenance | Restart reuses valid results without repeating full search |
| P4.9 | Implement dependency-aware invalidation | Changing one quant or driver invalidates only affected measurements |
| P4.10 | Add safe runtime adaptation with hysteresis, cooldown and rollback | No oscillation or unsafe model reload during active sessions |
| P4.11 | Add quality gates and last-known-good profile | No automatic profile promotion that violates quality constraints |

### Phase 5 — Configuration UX

Implement the configuration schema and CLI before a dashboard. Add a local web UI after the values and runtime controls are stable.

| ID | Atomic task | Acceptance |
|---|---|---|
| P5.1 | Define versioned configuration schema with auto/manual ownership | Every runtime option has a documented default and range |
| P5.2 | Add modes: Automatic, Optimal, Custom and Expert | Each mode maps to explicit configuration behavior |
| P5.3 | Add Speed and Intelligence preference sliders | Sliders weight optimization objectives; they do not map blindly to a quant level |
| P5.4 | Add concurrency and latency preference controls | User can prioritize responsiveness or aggregate throughput |
| P5.5 | Add workload profiles: interactive coding, batch, long context, reasoning/research and general chat | Profiles are generated from measured candidates |
| P5.6 | Add Expert controls for quantization, KV, DFlash2, threads, concurrency, batches, affinity and expert residency | Manual overrides are visible and reversible |
| P5.7 | Add local dashboard telemetry and optimization history | Charts show aggregate/per-session tok/s, TTFT, VRAM/RAM, active sequences and device split |
| P5.8 | Add profile export/import with fingerprints and provenance | Profiles are portable but revalidated against local hardware |

## Autotuning design

### First-run sequence

1. Discover hardware and software capabilities.
2. Inspect model and adapter metadata.
3. Validate available memory and reject unsafe combinations.
4. Run smoke tests and a short baseline.
5. Select a conservative initial profile and begin serving.
6. Continue bounded optimization in the background when resources are available.
7. Save results and reuse them on subsequent launches.

### Fingerprint and invalidation

Persist independent fingerprints for hardware, CPU backend, GPU backend/driver, model architecture/revision, each model file hash and quantization, adapter hash, KV format, context settings, and workload class.

Do not invalidate unrelated measurements. For example, a model quant change should invalidate model-specific memory/throughput/quality results but need not invalidate CPU topology discovery. A driver change invalidates GPU kernel measurements but not CPU-only measurements.

### Search strategy

Use hierarchical, bounded search rather than a full Cartesian product:

1. Validate model quant candidates.
2. Validate KV precision and context memory.
3. Tune CPU threads and CPU kernel variants independently.
4. Tune GPU kernels, batch sizes and GPU concurrency.
5. Tune sequence concurrency around the observed throughput plateau.
6. Test CPU/GPU interactions only after each backend is understood.
7. Test DFlash2 independently, then in selected combined configurations.
8. Keep a Pareto frontier across quality, throughput, latency, memory and reliability.

Use repeated measurements and robust summaries. Do not stop on one noisy flat result. A practical coarse concurrency sweep is 2, 3, 4, 6, 8, 12, 16, 24, 32, 40, 48, constrained by actual memory and runtime limits; refine around the best region. CPU threads are a separate axis.

### User preference model

- **Speed:** favors lower latency, efficient kernels and higher throughput when quality gates pass.
- **Intelligence:** favors higher-quality weight/adapter settings and verified reasoning behavior.
- **Concurrency:** responsive, balanced or aggregate throughput.
- **Latency:** low, balanced or flexible.
- **Automatic:** all decisions managed by the tuner.
- **Optimal:** best measured balanced Pareto profile for the current workload.
- **Custom:** preference controls influence objective weights.
- **Expert:** manual overrides for supported settings.

The Intelligence slider is not synonymous with quantization. Reasoning depth, adapter precision, weight quantization and speculative decoding are distinct controls. Never silently equate "more intelligent" with "Q8" or "slower".

## Benchmark gates

Every claimed win must include:

- Exact model and adapter file hashes.
- Exact quantization and tensor-type inventory.
- CPU/GPU hardware, driver, OS and build revision.
- Prompt set, context length, generation length, sampling settings and concurrency.
- Warm-up count, run duration, repetitions and variance.
- Prefill and decode rates, aggregate and per-session throughput, TTFT and tail latency.
- CPU utilization, memory bandwidth, RAM, VRAM, GPU utilization and PCIe transfer bytes.
- Quality results against a reference and task-level checks.
- Comparison against CPU-only and GPU-only baselines for hybrid claims.

Reject wins caused by shorter outputs, different prompt tokenization, warm-cache artifacts, thermal drift, changed sampling, or missing quality checks.

## Suggested immediate execution order

1. P0.1–P0.7: establish the exact code/model baseline.
2. P1.1–P1.6: CPU Q8 baseline and Q4_0 port/validation.
3. P2.1–P2.2: map current GPU constraints and profile Q8.
4. P1.7 and P2.3–P2.6: expand formats only where measured value justifies it.
5. P3.1–P3.4: add resource contracts and expert residency before attempting split compute.
6. P4.1–P4.5: first-run autotune for the proven single-device paths.
7. P3.5–P3.8 and P4.6–P4.11: experimental hybrid and adaptive optimization.
8. P5: configuration UI and profiles.

## Definition of done for the first meaningful milestone

- CPU Linux executable builds and runs normally without bare-metal boot.
- Existing Q8 behavior remains a regression baseline.
- Q4_0 export, loader, kernel, and reference tests pass on CPU.
- Exact Inkling GGUF metadata and adapter requirements are documented.
- Benchmark harness records reproducible CPU results and model quality.
- Autotune can discover hardware, run a short calibration, persist a profile and reuse it.
- No unsupported Inkling, Q4 GPU, hybrid, or DFlash2 capability is advertised as complete.
