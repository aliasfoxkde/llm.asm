# Inkling CPU/GPU quantization, heterogeneous memory, hybrid execution, and autotuning plan

**Date:** 2026-12-03  
**Branch:** planning/inkling-cpu-quant-hybrid-autotune  
**Status:** Proposed engineering plan. Tasks remain unimplemented until their acceptance gates pass.

> **Task tracking authority:** this document preserves the architecture, design rationale, implementation sequencing and acceptance philosophy. The current actionable checklist and status for each task live in [docs/TASKS.md](../TASKS.md) and [docs/tasks/](../tasks/README.md). When a task's status or wording differs between this plan and a phase checklist, the phase checklist is authoritative. Keep this file focused on the why/how; keep live checkboxes and evidence in the phase files.

## Documentation and AI workflow

The repository uses a layered documentation system:
- Root [README](../../README.md) is the concise user entrypoint.
- [docs/README](../README.md) maps the documentation system.
- [FEATURES.md](../FEATURES.md) is the user-facing support matrix.
- [TASKS.md](../TASKS.md) indexes atomic task checklists.
- [instructions/AGENT.md](../instructions/AGENT.md) is the canonical long-form agent prompt.
- [instructions/AI-WORKFLOW.md](../instructions/AI-WORKFLOW.md) defines work records, evidence, skills and tool lifecycle.
- Repository skills are stored under [../../.agents/skills/](../../.agents/skills/README.md).
- Current context, validated facts and work history live in [memory/](../memory/README.md), [knowledge/](../knowledge/README.md) and [history/](../history/README.md).

Short agent handoffs should refer to the relevant task ID and these canonical documents rather than copying this entire plan into each conversation.

## Objective

Build a measured, model-aware inference platform that can use two materially different Linux systems:

- **Fedora workstation:** Intel Core i5-13600K, NVIDIA RTX 5060 Ti 16GB, 32GB RAM.
- **Dell Precision T5500:** Intel Xeon X5675, 2× NVIDIA Tesla V100 16GB, 96GB RAM reported (verify).

The platform should support optimized CPU execution, architecture-specific GPU kernels, model-aware quantization, expert placement, shared host-resident lookup tables, optional CPU/GPU concurrent expert execution, and first-run hardware/model autotuning.

The architecture is described in [heterogeneous memory and hardware research](../research/2026-12-03-heterogeneous-memory-residency.md). The benchmark contract is in [benchmarks/README.md](../benchmarks/README.md).

The objective is not to claim a specific tokens/sec target. It is to establish correct per-system execution, trustworthy measurements, and the best quality/performance/memory profile for each workload.

## Non-goals for the first milestone

- Rewriting the entire engine or abandoning its NASM/PTX design.
- Requiring bare-metal boot, a custom OS, or privileged kernel access for normal Linux inference.
- Claiming general GGUF, Q4 GPU, Inkling, PLE/Engram, V100, or hybrid support before format-specific tests pass.
- Forcing the two machines to use the same ISA-specific binary or GPU kernel set.
- Treating CPU threads, GPU streams, and concurrent sequences as one parameter.
- Treating CPU RAM, each GPU's VRAM, and NVMe as one uniformly accessible memory pool.
- Pinning an arbitrarily large lookup table entirely in RAM.
- Enabling CPU/GPU hybrid scheduling by default before it beats the best single-backend path.
- Trading away adapter behavior or model quality silently.
- Integrating Amortyx or an OMP distribution into the inference core. They can consume a stable API later.

## Repository and source-control rules

The current aliasfoxkde/llm.asm repository descends from ryasrk/llm.asm, which itself derives from alesha-pro/llm.asm. Treat alesha-pro as the architectural upstream and ryasrk as a source of selected PTX CUDA implementation work.

- Keep origin pointed to aliasfoxkde/llm.asm.
- Add upstream for alesha-pro/llm.asm.
- Add ptx for ryasrk/llm.asm.
- Pin current SHAs for all three before porting.
- Do not merge the entire PTX fork into a newer upstream base.
- Keep source imports isolated and preserve license headers/provenance.
- Do not rename, detach, or recreate the GitHub repository during P0.
- A Git remote does not change GitHub's displayed fork parent. Consider a direct GitHub fork migration only after inventorying unique code, local branches, PRs, tags, and planning history.
- Keep this planning branch and the earlier Inkling/DFlash2 branch intact.

Suggested remote setup:

```bash
git remote -v
git remote add upstream https://github.com/alesha-pro/llm.asm.git
git remote add ptx https://github.com/ryasrk/llm.asm.git
git fetch upstream --tags
git fetch ptx --tags
```

If upstream already points to ryasrk, rename that remote to ptx before adding the official upstream. Start new architectural baselines from a pinned upstream commit only after comparing the fork-specific code. Port GPU components selectively: CUDA Driver API initialization, device discovery, PTX kernels, launch/synchronization, tests, and only still-relevant server functionality.

## Target-system compatibility contract

| Target | CPU requirement | GPU requirement | Primary gate |
|---|---|---|---|
| Fedora i5-13600K + RTX 5060 Ti 16GB | AVX2 path, safe scalar fallback, P-core/E-core-aware tuning | CC 12.0 path | Reproduce current supported Q8/ternary baseline and run CPU quantization |
| Dell T5500 + X5675 + 2× V100 16GB | SSE4.2-compatible baseline; never assume AVX2 | CC 7.0 Volta path; current PTX fork documents CC 8.0+ | Verify T5500 power/cooling and actual topology, then implement and validate V100 path |

Important hardware gates:
- The X5675 is listed with SSE4.2, not AVX2. CPU code must not execute unsupported instructions. Use runtime dispatch from a conservative baseline.
- The i5-13600K is listed with AVX2. Verify actual runtime CPU features and OS state.
- RTX 5060 Ti is CC 12.0; V100 is CC 7.0. Keep the existing CC 8.0+ path intact and add a separately gated Volta implementation if needed. PTX JIT alone does not establish compatibility.
- Dell's T5500 specification describes PCIe Gen2 graphics slots up to 150W. A V100 PCIe 16GB board is specified at 250W. Verify exact card SKU, auxiliary power, PSU, cabling, cooling and chassis fit before dual-GPU stress tests. Treat unresolved power/thermal compatibility as a hard blocker.
- Verify the reported 96GB RAM against BIOS, dmidecode and OS. Do not infer official platform support or memory bandwidth from the reported capacity.
- Detect PCIe negotiated speed/width, BAR1, peer access and NVLink. Do not assume V100 boards have NVLink or that P2P is available between these PCIe slots.

## Working architecture

Keep the existing Linux CPU and PTX GPU backends distinct behind a small execution interface. Add common model metadata, benchmark, profile, residency, and scheduler layers incrementally.

- **Model ingestion:** GGUF metadata/tensor inventory, tokenizer, architecture validation, adapter manifest, quantization inventory, and optional PLE/Engram table inventory.
- **CPU backend:** scalar/safe baseline, AVX2 path for the i5, SSE4.2-compatible path for the X5675, explicit dispatch and parity.
- **GPU backend:** existing CC 8.0+ path for the RTX 5060 Ti; separate CC 7.0 Volta path for V100 if justified. Preserve existing Q8 and ternary support.
- **Memory manager:** canonical host mappings, bounded pinned staging buffers, per-GPU mappings and caches, expert residency, transfer and ownership telemetry.
- **Hybrid coordinator:** optional CPU/GPU placement and concurrent expert execution with bounded queues and explicit synchronization.
- **Autotuner:** deterministic discovery, calibration, constrained search, quality gates, persistent profiles, and runtime adaptation.
- **Control surface:** CLI/config first; local dashboard and sliders after the configuration schema stabilizes.
- **Compatibility API:** retain/extend OpenAI-compatible serving after execution semantics and resource isolation are stable.

### Memory and expert semantics

- A CPU can dispatch GPU work using an expert already resident in that GPU's VRAM. The GPU executes the expert; do not copy its weights to RAM solely because CPU orchestrates it.
- A CPU cannot perform its own normal SIMD matrix operations against VRAM-only expert weights. CPU execution requires a host-resident copy or a staged representation.
- The canonical n-gram/PLE table may live in host RAM or a file-backed mapping and be shared by CPU and all GPUs through host mappings or batched row transfers.
- Shared host backing does not mean shared VRAM or device-local bandwidth. Mapped host reads cross the interconnect; random reads can be costly.
- Use bounded pinned windows, CPU row gathering, asynchronous batched transfers, and optional per-GPU hot-row caches.
- Each GPU has its own device mapping, queues, cache, and synchronization. Shared data is immutable for the initial inference design.
- Distinguish trained model PLE/Engram tables, runtime prompt-lookup n-gram caches, and DFlash2 draft state.

## Phased task plan

### Phase 0 — Establish source, hardware, and model truth

| ID | Atomic task | Acceptance |
|---|---|---|
| P0.1 | Record repository origin, official upstream and PTX remotes; capture branch/commit SHAs and ancestry | Reproducible source manifest committed |
| P0.2 | Diff current fork against pinned upstream and pinned PTX commits | Code ownership map: inherited, PTX-specific, user-specific, conflicting |
| P0.3 | Build current CPU and GPU targets on Fedora; record exact toolchain, driver and commands | Clean baseline build or isolated blockers |
| P0.4 | Capture Fedora CPU ISA, core topology, memory, RTX model/CC/VRAM, PCIe and driver inventory | Machine-readable hardware manifest |
| P0.5 | Capture T5500 CPU ISA, sockets, actual RAM/DIMMs, both GPU SKUs, PCIe links, BAR1, PSU/cabling and thermal inventory | Machine-readable manifest; power/thermal gate explicitly passed or blocked |
| P0.6 | Run existing test, parity, server and regression suites before implementation | Baseline report with pass/fail and known failures |
| P0.7 | Pin exact Inkling model, Pi-adapted GGUF, tokenizer, adapter and candidate quant revisions by commit/file hash | Immutable model manifest |
| P0.8 | Inspect GGUF metadata and enumerate tensor names, shapes, type IDs, offsets, sizes and alignment | Machine-readable inventory cross-checked with independent reader |
| P0.9 | Verify architecture, expert routing, shared experts, loops/passes, tokenizer/template and active/total parameter counts | Architecture note backed by exact files and metadata |
| P0.10 | Inventory Pi adapter tensors, shapes, scaling, target modules and required precision | Adapter manifest and loadability decision |
| P0.11 | Determine whether a PLE/Engram table exists; inventory table bytes, dtype, row shape, hash function and lookup pattern | Table inventory or explicit not-present finding |
| P0.12 | Verify normal Linux CPU execution path independently from bare-metal build | Linux run instructions and baseline; no bare-metal dependency |

### Phase 1 — CPU execution tiers and quantization

| ID | Atomic task | Acceptance |
|---|---|---|
| P1.1 | Define the current CPU ISA floor | Existing optimized code requirements and unsafe fallback assumptions are audited |
| P1.2 | Detect CPU and OS-enabled vector features | CPUID/XCR0 facts and compatible kernel family are reported and unit-tested |
| P1.3 | Gate optimized inference before argument parsing/loading | Unsupported requests fail closed; supported diagnostics remain available |
| P1.4 | Establish the Fedora i5 Q8 affinity/thread baseline | Fixed-token raw runs cover P/E/mixed affinity and 1/4/8 threads |
| P1.5 | Establish the X5675 Q8 reference baseline | Safe SSE4.2/scalar Q8 path passes correctness and whole-binary ISA checks before inference |
| P1.6 | Add ISA dispatch regression coverage | Supported/fallback selection, unsupported rejection and hybrid-core behavior are covered |
| P1.7 | Pin upstream Q4_0 format rules | Immutable source revision documents block, scale, nibble, row and container rules |
| P1.8 | Implement an independent Q4_0 reference quantizer | Fixed packed vectors and deterministic quantize/dequantize metrics pass |
| P1.9 | Add versioned per-tensor storage metadata | Legacy Q8 remains readable; v3 descriptors round-trip and malformed containers reject |
| P1.10 | Implement the AVX2 Q4_0 CPU kernel | Reference parity passes across representative shapes, row ranges and alignments |
| P1.11 | Implement a safe Q4_0 CPU fallback | Same declared output tolerance on X5675 and i5 without unsupported instructions |
| P1.12 | Integrate mixed per-tensor Q4/Q8 inference | Manifest reports actual tensor precision and mixed layouts run correctly |
| P1.13 | Gate quantization quality against BF16/F16 | Predeclared logit, cosine/KL, perplexity and task thresholds pass |
| P1.14 | Benchmark CPU quantization formats | Raw and summarized Q8/Q4 results cover both systems without extrapolation |
| P1.15 | Evaluate additional Q4_K/Q5_K/Q6_K formats | Proceed/defer decision follows measured quality, speed and memory value |
| P1.16 | Document tested CPU support boundaries | ISA/build/model scope is explicit for both CPU tiers; Q8 regression remains intact |
| P1.17 | Build a pure CPU Inkling2Loop layer-visit/state-slot reference | Pinned 24-layer, three-pass fixture maps 48 visits to 48 independent state slots while sharing core weights; malformed/varying loops reject |
| P1.18 | Add a pure CPU reference for pass restarts, previous-pass messages and controller gates | Fixed synthetic vectors match source equations; malformed dimensions fail closed; no assembly/GPU execution |
| P1.19 | Validate pinned loop-controller/query tensor mappings against source | All expected names, F32 types, shapes and core-layer coverage match official IQ3_S metadata; malformed inventories reject |
| P1.20 | Map pinned GGUF tensor types to implemented `.asmbin` formats | Direct F32/Q8_0/Q4_0 compatibility and every unsupported raw type are enumerated before selecting a decoder/conversion task |
| P1.21 | Specify one metadata-only Inkling tensor mapping slice | F32 controller/query names, shapes and destination identity are specified and checked without reading tensor payloads |

Atomic task status and evidence live in the canonical [P1 checklist](../tasks/phase-1-cpu-dispatch-quantization.md); this table is the phase-level plan.

### Phase 2 — GPU capability tiers and multi-GPU execution

| ID | Atomic task | Acceptance |
|---|---|---|
| P2.1 | Inventory current PTX feature requirements and kernel architecture assumptions | Explicit feature matrix with minimum compute capability per kernel |
| P2.2 | Reproduce existing Q8/ternary baseline on RTX 5060 Ti | Current GPU path remains a regression control |
| P2.3 | Profile RTX Q8 weight traffic, occupancy, registers, VRAM, transfer and launch overhead | GPU baseline report |
| P2.4 | Implement isolated Q4 GPU unpack/dot prototype on CC 12.0 | Reference and kernel tests pass before model-loader integration |
| P2.5 | Establish a Volta CC 7.0 test target and kernel compatibility plan | Small kernel smoke suite runs on V100, or a documented blocker |
| P2.6 | Port/implement Volta-compatible kernel subset behind explicit CC dispatch | No unsupported instructions; NumPy/reference and end-to-end parity |
| P2.7 | Integrate V100 model execution only after the required kernel set passes | Single-V100 model inference, quality and memory tests |
| P2.8 | Discover V100-to-V100 peer capability, NVLink, PCIe topology and link status | Machine-readable per-direction topology report |
| P2.9 | Benchmark single-V100 vs dual-V100 with independent request engines | Aggregate throughput and latency, no assumed model-parallel speedup |
| P2.10 | Prototype a specific multi-GPU partition only if topology and model allow it | Correctness plus end-to-end win over one V100 |
| P2.11 | Preserve separate per-architecture kernel manifests and minimum-driver requirements | RTX and V100 support claims remain distinct and tested |

### Phase 3 — Shared host-memory tables and expert residency

| ID | Atomic task | Acceptance |
|---|---|---|
| P3.1 | Define memory-region descriptors: owner, backing, device mappings, mutability, lifetime, references | Unit tests cover ownership and lifecycle transitions |
| P3.2 | Implement read-only host file mapping for large lookup tables | Reopen and remap without copying full table into a heap allocation |
| P3.3 | Prototype bounded page registration / pinned staging buffers | No unbounded pinning; limits and failures reported |
| P3.4 | Map a single immutable host allocation for CPU and all supported GPUs | CPU plus each GPU can read identical test data correctly |
| P3.5 | Benchmark mapped-host direct random reads against CPU gather + batched H2D | Latency/bandwidth across access patterns and concurrency recorded |
| P3.6 | Implement per-GPU asynchronous staging queues and reusable buffers | Overlap is measured; no data races or lifetime errors |
| P3.7 | Implement per-GPU hot-row cache for PLE/Engram data | Hit/miss, bytes, eviction, and correctness verified |
| P3.8 | Implement CPU-side shared canonical table access and row gather | CPU and GPU see identical row IDs/content |
| P3.9 | Define expert residency metadata and bounded VRAM/host caches | Residency, in-flight references and eviction are observable |
| P3.10 | Keep GPU-resident experts local while CPU routes/dispatches GPU kernels | No unnecessary VRAM-to-host expert copy; outputs match reference |
| P3.11 | Add host-resident CPU expert execution | Correctness and direct CPU throughput baseline |
| P3.12 | Prototype CPU/GPU concurrent execution of different selected experts | Correct aggregation; end-to-end improvement over best single backend |
| P3.13 | Add backpressure, failure handling and safe fallback under memory pressure | No corrupt sessions, duplicate loads, deadlocks or uncontrolled OOM |
| P3.14 | Keep hybrid policies opt-in until all relevant acceptance gates pass | Default path remains stable and reversible |

### Phase 4 — First-run autotuning and persistent optimization profiles

Autotune runs hardware/model discovery and a short calibration on first launch. It must not block usability behind an exhaustive search. Deeper search is bounded and optional.

| ID | Atomic task | Acceptance |
|---|---|---|
| P4.1 | Discover CPU ISA/topology, P/E cores, affinity/cgroup limits, RAM/NUMA | Stable CPU fingerprint |
| P4.2 | Discover each GPU's model, CC, VRAM, driver, PCIe, BAR1, peer access and mapped-host capabilities | Per-device and topology fingerprints |
| P4.3 | Inspect model architecture, tensor types, quantization, adapter and lookup tables | Model/runtime compatibility report |
| P4.4 | Run safe CPU and supported single-GPU calibration | Initial usable profile with bounded calibration budget |
| P4.5 | Tune CPU worker count, affinity, ISA routes and CPU expert workload independently | Repeated per-CPU measurements with quality/parity gates |
| P4.6 | Tune supported GPU kernels, batch, streams and per-device concurrency | Valid route and resource limits established before timing |
| P4.7 | Tune table staging, pinned windows, row caches and lookup policy | Transfer/cache metrics tied to table/model/hardware identity |
| P4.8 | Keep CPU workers, GPU streams, active sequences and engines independent | Separate measurements for each concurrency dimension |
| P4.9 | Run bounded hierarchical search only over preflight-eligible candidates | Budgeted repeated search preserves best and near-best alternatives |
| P4.10 | Persist winning/alternate profiles, raw measurements, confidence and provenance | Restart verifies and reuses results without a full rescan |
| P4.11 | Implement selective dependency invalidation | Driver change invalidates GPU tests but not CPU results; model/table changes invalidate only dependent measurements |
| P4.12 | Add hysteresis, cooldown, rollback and safe profile promotion | No oscillation or unsafe reload during active sessions |
| P4.13 | Maintain a multi-objective Pareto frontier | Explainable selection across quality, latency, throughput, memory and reliability |
| P4.14 | Add DFlash2 only after target/draft compatibility is established | Draft length/quant sweeps include net throughput, memory and quality |

### Phase 5 — Configuration UX

Implement the configuration schema and CLI before a dashboard. Add a local web UI after runtime controls stabilize.

| ID | Atomic task | Acceptance |
|---|---|---|
| P5.1 | Define versioned configuration schema with auto/manual ownership | Every option has documented default and range |
| P5.2 | Add Automatic, Optimal, Custom and Expert modes | Each maps to explicit behavior |
| P5.3 | Add Speed and Intelligence preference sliders | Sliders weight objectives; they do not map blindly to quantization |
| P5.4 | Add concurrency and latency preferences | Responsive, balanced and aggregate-throughput policies |
| P5.5 | Add workload profiles: interactive coding, batch, long context, reasoning/research and general chat | Profiles derive from measured candidates |
| P5.6 | Add Expert controls for quantization, KV, DFlash2, CPU threads/affinity, per-GPU batch, concurrency, table caching and expert residency | Overrides are visible and reversible |
| P5.7 | Add local dashboard telemetry and optimization history | Show per-device usage, memory, transfer, cache hits, throughput and latency |
| P5.8 | Add profile export/import with hardware/model fingerprints and provenance | Portable profiles are revalidated locally |

## Autotuning design

### First-run sequence

1. Discover CPU, GPU, PCIe, peer access, memory and platform constraints.
2. Inspect model, adapter, quantization and optional PLE/Engram table.
3. Validate the physical platform safety gates (including T5500 power/cooling).
4. Validate memory capacity and reject unsafe configurations.
5. Run smoke tests and a short per-backend baseline.
6. Select a conservative profile for the capabilities that actually passed.
7. Start serving; run bounded optional tuning only when safe.
8. Save measurements and reuse them on subsequent launches.

### Fingerprints and invalidation

Persist separate fingerprints for:
- CPU model/stepping/ISA/topology and CPU backend build;
- each GPU model/CC/driver/firmware/PCIe route and GPU backend;
- GPU-to-GPU topology and peer access;
- host RAM/NUMA and table backing format;
- model architecture/revision, model file hashes, quantization and tensor inventory;
- adapter hash, lookup-table hash/layout, KV format and context;
- workload class, batch, concurrency and scheduler.

Do not invalidate unrelated measurements. Model quantization invalidates model-specific quality/memory/throughput but not CPU topology. A driver update invalidates affected GPU kernel tests but not CPU-only measurements. A table layout or hash change invalidates table-cache/staging measurements.

### Search strategy

Use hierarchical, bounded search rather than a full Cartesian product:
1. Validate model formats and quality.
2. Validate KV precision and context memory.
3. Tune CPU kernels/threads separately on each CPU.
4. Tune each supported GPU architecture separately.
5. Tune multi-GPU only if peer/topology and model partitioning support it.
6. Tune table access/staging/caching based on measured lookup patterns.
7. Tune expert residency and concurrent CPU/GPU execution.
8. Tune sequence concurrency around the observed throughput plateau.
9. Test DFlash2 independently, then in selected combined configurations.
10. Keep a Pareto frontier across quality, throughput, latency, memory, transfers, and reliability.

Use repeated measurements and robust summaries. Do not stop on one noisy flat result. CPU threads, GPU workers, device streams and sequence concurrency are independent tuning axes.

The pure planner contract is implemented in `scripts/bounded_search.py` (P4.9a). A caller supplies stable candidate IDs, contiguous refinement stages, estimated probe durations, and eligibility results produced by capability/quality preflight. Each later-stage candidate names its parent in the prior stage. The planner returns the next deterministic probe batch, repeat indices, stop reason, current leader and near-best alternatives; it does not execute commands, apply profiles, or acquire GPU locks. The evaluator loop in `scripts/bounded_search_runner.py` (P4.9b.1) repeatedly requests one planned probe, measures its duration and passes a remaining-time timeout to the caller-owned evaluator. `scripts/bounded_cpu_calibration.py` (P4.9b.2a) and `scripts/bounded_gpu_calibration.py` (P4.9b.3) bind the loop to supported Qwen3 CPU and Volta probes with capability, quality, exact-UUID, exclusive-lock and live-state gates. Real bounded T5500 CPU and GPU1 searches are recorded in the P4.9b.2b and P4.9b.3 reports. These evaluators do not add Inkling/Qwen4 runtime support or tune unsupported model/backend combinations.

### User preference model

- **Speed:** favors low latency and higher throughput when quality gates pass.
- **Intelligence:** favors higher-quality weights/adapter settings and verified reasoning behavior.
- **Concurrency:** responsive, balanced or aggregate throughput.
- **Latency:** low, balanced or flexible.
- **Automatic:** all decisions managed by tuner.
- **Optimal:** best measured balanced Pareto profile for the current workload.
- **Custom:** preference controls influence objective weights.
- **Expert:** manual overrides for supported settings.

The Intelligence slider is not synonymous with quantization. Reasoning depth, adapter precision, weight quantization, PLE precision and speculative decoding are distinct controls. Never silently equate intelligence with Q8 or slower execution.

## Benchmark gates

Every claimed win must include exact model/adapter/table hashes, hardware/driver/OS/build, actual topology, prompt and output lengths, sampling, concurrency, warm-up, repetitions, variance, quality, memory, transfer bytes and raw logs.

For hybrid or multi-GPU claims, compare against the best single-backend result under the same workload. Reject wins caused by different tokenization, shorter outputs, warm-cache artifacts, thermal drift, missing quality checks, or unreported power/PCIe limits.

See [benchmarks/README.md](../benchmarks/README.md) for the required run manifest and matrix.

## Suggested immediate execution order

1. **P0.1–P0.6:** pin source ancestry, inventory both actual systems, validate T5500 physical safety, and reproduce all existing regressions.
2. **P0.7–P0.12:** pin the exact model/adapter and inventory tensors and any PLE/Engram table.
3. **P1.1–P1.5:** CPU dispatch and comparable Q8 baselines on both CPU generations.
4. **P1.6–P1.10:** implement/reference-test Q4_0 and mixed tensor storage.
5. **P2.1–P2.3:** preserve and profile the RTX path.
6. **P2.5–P2.9:** assess and implement a Volta path; verify dual-V100 topology before multi-GPU work.
7. **P3.1–P3.8:** implement shared table mapping, staging and per-GPU row caches.
8. **P3.9–P3.14:** expert residency and measured concurrent CPU/GPU expert execution.
9. **P4:** autotune only validated combinations and persist profiles.
10. **P5:** CLI/config first, dashboard later.

## Definition of done for the first meaningful milestone

- Official upstream, PTX source and working fork commits are pinned and documented.
- Both target machines have verified runtime hardware manifests.
- T5500 dual-V100 physical power/cooling compatibility is verified before stress testing.
- CPU Linux execution works without bare-metal boot.
- i5 AVX2 and X5675 safe/SSE4.2 CPU paths are separately identified and tested, or the X5675 limitation is explicitly documented.
- Existing RTX 5060 Ti Q8/ternary behavior remains a regression baseline.
- Q4_0 exporter, loader, kernel and reference tests pass on CPU.
- V100 is either demonstrated on a CC7.0-specific kernel path or clearly marked unsupported; no false CC8+ compatibility claim.
- Exact Inkling GGUF metadata, adapter requirements and optional PLE/Engram table inventory are documented.
- Benchmark harness records per-system CPU/GPU, memory and transfer metrics.
- Shared host-table prototype proves correct CPU and multi-GPU visibility; performance policy is selected from measurement.
- Autotune can discover the actual hardware, run a short calibration, persist a profile and reuse it.
- No unsupported Inkling, Q4 GPU, V100, hybrid or DFlash2 capability is advertised as complete.
