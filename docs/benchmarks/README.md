# Benchmark protocol

## Principles

- Compare like with like: identical model files, prompt tokens, context, output length, sampling, warm-up, concurrency and hardware state.
- Measure the full request, not only a favorable microkernel.
- Keep CPU-only, GPU-only, multi-GPU and hybrid results separate.
- Repeat runs and report median plus spread; preserve raw output.
- Run quality checks alongside speed tests.
- Record failures, OOMs, incompatibilities and thermal/power throttling. Do not silently omit them.
- Keep one heavy GPU workload per physical host at a time unless the experiment explicitly measures contention.
- Never run the T5500 dual-V100 stress matrix until card SKU, auxiliary power, PSU/cabling, airflow and cooling have been verified.

## Target systems and test intent

| System | Hardware | Required test lanes |
|---|---|---|
| Fedora | i5-13600K (6 P + 8 E cores / 20 threads), RTX 5060 Ti 16GB (CC 12.0), 32GB RAM | AVX2 CPU, P/E affinity, existing RTX PTX backend, model/table staging, concurrency |
| Dell Precision T5500 | Xeon X5675 (SSE4.2), 2× V100 16GB (CC 7.0 each), 96GB RAM reported | Scalar/SSE4.2 CPU, Volta compatibility, single/dual GPU, PCIe Gen2 topology, host table and expert residency |

Treat the hardware rows as initial user-reported inventory. Record actual system values from each test run. For the T5500, also record card variant, negotiated PCIe links, power-limit and thermal conditions, GPU count visible to the driver, and whether NVLink/P2P is actually present.

The current PTX fork documents compute capability 8.0+. A V100 result is valid only after a CC7.0-capable kernel path is implemented and passes kernel and model-level correctness. Do not report V100 as supported because the CUDA driver enumerates it.

## Required run manifest

Each benchmark run should emit a machine-readable JSON manifest with:

- run ID, timestamp, git commit, source remotes/SHAs, dirty-tree state, build flags and binary hash;
- OS/kernel, CPU model/stepping/ISA/topology, P-core/E-core mapping where available, allowed CPU set, RAM/NUMA and cgroup limits;
- captured `--cpu-info` output, parsed CPU features and selected startup kernel family. Keep these separate from the user-provided backend/build labels; this is not a per-operator trace;
- GPU model, PCI IDs, compute capability, VRAM, driver/runtime/PTX versions;
- PCI bus ID, negotiated PCIe generation/width, BAR1, GPU-to-GPU peer capability, NVLink status and mapped-host-memory support;
- model architecture/config revision, tokenizer/template revision;
- model, adapter and optional lookup-table hashes; GGUF tensor inventory and quantization;
- table layout (row count, row width, dtype, hash/index function), access policy, cache capacity and hit-rate counters;
- KV format/context, DFlash2 model/config/draft length if enabled;
- execution backend, CPU threads/affinity, P/E policy, GPU ID(s), GPU batch, active sequences and scheduler policy;
- expert placement map, resident bytes, load/eviction counts, cache hits/misses and transfer route;
- host-to-device/device-to-host bytes and timings, pinned-buffer sizes and direct-mapped host accesses where applicable;
- prompt dataset/hash, prompt token count, generated token count, sampling parameters;
- warm-up count, measured repetitions, duration, thermals, clocks, power and throttling notes.

## Metrics

| Metric | Definition |
|---|---|
| Prefill tok/s | Prompt tokens processed per second |
| Decode tok/s | Generated tokens per second, reported per sequence and aggregate |
| Aggregate throughput | Sum of completed output tokens across concurrent sessions / wall time |
| TTFT | Request start to first generated token |
| Useful-result latency | Request start to first validated usable result, where measurable |
| Tail latency | p95/p99 request or inter-token latency |
| CPU utilization | Per-core and aggregate utilization; separate P/E core load where available |
| Host memory | RSS, mapped model/table bytes, page faults and peak RAM |
| GPU memory | Allocated/reserved VRAM, BAR1 and peak VRAM |
| GPU utilization | SM activity and memory utilization where available |
| PCIe traffic | Host-to-device and device-to-host bytes/time |
| Peer transfer | GPU-to-GPU bytes/time and P2P enabled/disabled state |
| Expert cache | Hit/miss, load/eviction counts, resident bytes and load latency |
| Table cache | Row hit/miss, row gather time, pinned bytes, H2D bytes and staging latency |
| Speculation | Draft tokens, accepted tokens, acceptance distribution and net speedup |
| Quality | Logit error, cosine/KL, perplexity and task-level correctness as appropriate |
| Reliability | OOM, fallback, retry, device-reset, timeout and incorrect-output counts |

## Test matrix

### A. CPU backends

1. i5-13600K safe baseline and AVX2 path at one thread, P-core-only, E-core-only, mixed P/E, physical-core and logical-thread scaling.
2. X5675 safe baseline and SSE4.2-compatible path. Confirm no AVX/AVX2 instructions execute.
3. Q8 baseline on both machines with identical inputs and precision.
4. Q4_0 on both supported CPU paths; compare quality, throughput, memory, cache behavior and thread scaling.
5. Q4_K and Q5/Q6 only after format and kernel correctness.
6. Pinned vs unpinned and affinity policies; report saturation rather than assuming maximum threads wins.

### B. GPU and multi-GPU backends

1. RTX 5060 Ti existing Q8/ternary baseline at matched contexts/concurrency.
2. RTX 5060 Ti new formats only after isolated kernel/reference validation.
3. V100 CC7.0 kernel smoke tests, then model-level tests only after Volta-specific compatibility is proven.
4. Single V100 vs second V100 added: same model/workload, report aggregate and per-request performance.
5. Compare independent per-GPU request engines separately from model-parallel execution.
6. Verify peer access in both directions; test P2P only if available. Record PCIe Gen2 link width/speed and any NVLink presence.
7. Preserve failed/unsupported cases as results; do not omit a system because its backend is not yet compatible.

### C. Shared n-gram / PLE table

1. Use the exact checkpoint's table artifact and lookup implementation; record table hash, dtype, row shape, hashing and access distribution.
2. Compare CPU random lookup from resident RAM or file-backed mapping.
3. Compare GPU direct reads from bounded mapped/pinned host pages.
4. Compare CPU row gather plus batched asynchronous H2D.
5. Compare per-GPU hot-row cache with no GPU cache.
6. Sweep row locality, batch size, pinned window size, hit rate, number of GPUs and concurrent sequences.
7. Measure page faults, host bandwidth, PCIe traffic, H2D time, kernel stalls, table-cache hit rate and end-to-end tokens/sec.
8. Verify that CPU and all GPUs read identical rows from the canonical backing. For multi-GPU, each device mapping and cache must be tracked separately.

Mapped host memory is shared host backing, not local VRAM. Direct remote reads should be treated as an experimental access policy; for random high-volume access, CPU gather and batched transfers may be faster.

### D. Expert residency and hybrid execution

1. GPU-resident expert: CPU dispatches work and GPU executes without copying weights to host.
2. Host-resident expert: CPU execution against host weights.
3. Cold expert: NVMe/file-backed load, host staging, optional GPU promotion.
4. Compare all-GPU, all-CPU, GPU-hot/host-warm and GPU-hot/host-cold policies.
5. Compare concurrent CPU and GPU execution of different experts against the best single backend.
6. Include transfer, queue, synchronization, routing and aggregation overhead in end-to-end results.
7. Sweep concurrency and memory pressure; verify bounded memory, no duplicate in-flight loads, safe eviction and clean fallback.

### E. Autotuning

1. Record cold first-run discovery and short calibration duration.
2. Verify that cached profiles are reused on unchanged hardware/model/config.
3. Change one dependency at a time (CPU backend, GPU driver, model quantization, adapter, lookup table, context) and verify selective invalidation.
4. Ensure unsupported combinations are excluded before benchmarking.
5. Verify last-known-good profile, rollback, hysteresis and cooldown.

## Anti-artifact controls

- Pin or record CPU affinity and cgroup quotas.
- Record clocks, thermals and power limits; allow cooldown between long runs.
- Distinguish cold storage reads, warm page cache, and warm model/cache state.
- Ensure each candidate generates the same number of tokens or use a fixed token-ID workload.
- Avoid comparing different tokenizer or chat-template behavior.
- Use enough repetitions to expose variance.
- Preserve failed runs, benchmark logs, OOMs, fallbacks and unsupported-path errors.
- A hybrid win must repeat against the best single-backend baseline under the same model, prompt, output length, quality gate and thermal state.


## Public benchmark extension (planned)

The [P7 plan](../planning/2026-12-09-benchmark-platform-product-plan.md) adds versioned public run artifacts, sanitizer, GitHub PR submission and a generated static explorer. This local protocol remains authoritative; extend it rather than creating a conflicting native schema.

Every public run identifies protocol/preset/workload, model/tokenizer/template/adapter, runtime commit/build, hardware/driver and deployment cohort. Separate native-tuned, native-portable, container, VM, installed WebOS, live ISO, browser WebGPU/WASM, mobile and remote. The user previews redaction. Trusted base-branch CI validates artifacts only; never executes contributor code. Generated data comes from accepted immutable records. Protocol-valid is not reproduced. Keep speculative stream-event and accepted-token semantics explicit.
