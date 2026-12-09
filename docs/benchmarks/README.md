# Benchmark protocol

## Principles

- Compare like with like: identical model files, prompt tokens, context, output length, sampling, warm-up, concurrency and hardware state.
- Measure full requests, not only favorable microkernels.
- Keep CPU-only, GPU-only, multi-GPU and hybrid results separate.
- Repeat runs; report median/spread and preserve raw output.
- Run quality checks with speed tests.
- Record failures, OOMs, incompatibilities and power/thermal throttling.
- One heavy GPU workload per host unless measuring contention.
- Do not run T5500 dual-V100 stress until card SKU, auxiliary power, PSU/cabling, airflow and cooling are verified.

## Target systems

| System | Hardware | Lanes |
|---|---|---|
| Fedora | i5-13600K, RTX 5060 Ti 16GB CC12.0, 32GB RAM | AVX2 CPU, P/E affinity, RTX PTX, staging and concurrency |
| Dell T5500 | Xeon X5675 SSE4.2, 2× V100 16GB CC7.0, 96GB RAM reported | scalar/SSE4.2, Volta, single/dual GPU, PCIe Gen2, staging |

Treat inventory as user-reported until each run captures actual values. For T5500 record card variant, negotiated PCIe, power/thermal, device visibility and actual NVLink/P2P. Current PTX docs state CC8.0+; V100 is supported only after separate CC7 kernel and model tests. Enumeration is not support.

## Required run manifest

- run ID, timestamp, git commit, remotes/SHAs, dirty state, build flags and executable hash;
- OS/kernel, CPU model/stepping/ISA/topology, P/E mapping, affinity, RAM/NUMA/cgroup limits;
- captured CPU feature and startup kernel selection; separate from user build label;
- GPU model/PCI IDs/compute capability/VRAM/driver/runtime/PTX versions;
- PCI bus, negotiated PCIe gen/width, BAR1, peer and NVLink status, mapped-host-memory;
- model architecture/config and tokenizer/template revision;
- model/adapter/table hashes, GGUF inventory and quantization;
- table layout/hash/access/cache/hit counters;
- KV format/context, DFlash2 model/config/draft length;
- execution backend, CPU threads/affinity, GPU IDs/batch, concurrency and scheduler;
- expert placement/residency/load/eviction/cache counters;
- H2D/D2H bytes/timing, pinned buffer size and mapped-host reads;
- prompt fixture hash/token count, generated count and sampling;
- warmups/repetitions/duration, clocks/thermals/power/throttle.

## Metrics

| Metric | Definition |
|---|---|
| Prefill tok/s | Prompt tokens / measured prefill time |
| Decode tok/s | Output tokens / decode time, per-sequence and aggregate |
| Aggregate throughput | Sum of completed output tokens / wall time |
| TTFT | Client request start to first output event |
| Useful-result latency | Start to first independently validated usable result |
| Tail latency | p95/p99 request or inter-token latency |
| CPU | Per-core/aggregate utilization and P/E breakdown |
| Host memory | RSS, mapped bytes, faults and peak RAM |
| GPU memory/utilization | Allocated/reserved/peak VRAM and activity |
| PCIe/peer | Transfer bytes/time and P2P state |
| Expert/table cache | Hit/miss, load/eviction, residency and staging |
| Speculation | Draft/accepted counts, acceptance distribution, net speedup |
| Quality | Logit error, cosine/KL, perplexity and task correctness |
| Reliability | OOM, fallback, retry, reset, timeout and incorrect output |

## Test matrix

### CPU
1. i5 safe baseline/AVX2 at one thread, P-only, E-only, mixed, physical/logical scales.
2. X5675 safe baseline/SSE4.2; prove no AVX/AVX2 executed.
3. Q8 on both systems matched.
4. Q4_0 on supported CPU paths with quality/memory/thread scaling.
5. Q4_K/Q5/Q6 only after format/kernel correctness.
6. Pinned/unpinned and affinity policies; find saturation.

### GPU and multi-GPU
1. RTX 5060 Ti existing Q8/ternary matched context/concurrency.
2. New formats only after isolated reference validation.
3. V100 CC7 kernel smoke, then model tests after Volta proof.
4. Single V100 vs second V100 same workload, per-request/aggregate.
5. Independent per-GPU request engines vs model parallelism.
6. Verify peer access both directions; record PCIe Gen2 and NVLink.
7. Preserve unsupported/failure cases.

### Shared table and experts
1. Exact checkpoint table/hash/layout/hash function/access pattern.
2. CPU random RAM/file mapping; GPU mapped/pinned reads; CPU gather + async H2D; GPU hot-row cache.
3. Sweep locality, batch, pinned window, hit rate, GPU count and concurrency.
4. Measure page faults, host bandwidth, PCIe traffic, H2D, kernel stalls, cache hits and E2E tok/s.
5. Compare GPU-resident expert, host-resident expert, cold expert and hybrid execution with transfer/queue/sync overhead included.
6. Verify bounded memory, no duplicate load, safe eviction and fallback.

### Autotuning
1. Record discovery/calibration cost and reuse.
2. Change one dependency at a time and verify selective invalidation.
3. Reject unsupported combos before search.
4. Verify last-known-good, rollback, hysteresis/cooldown.

## Anti-artifact controls

- Pin/record affinity and cgroups.
- Record clocks/thermal/power; cooldown.
- Distinguish cold storage, warm page cache and warm model/cache.
- Fixed output token count or fixed token-ID workload.
- Same tokenizer/template.
- Enough repetitions to expose variance.
- Preserve all failures and unsupported-path errors.
- Hybrid win must repeat against best single backend at equal quality/workload/thermal conditions.

## Public benchmark extension (planned)

The [P7 plan](../planning/2026-12-09-benchmark-platform-product-plan.md) adds versioned public run artifacts, sanitizer, GitHub PR submission and a generated static explorer. This local protocol remains authoritative; extend it rather than creating a conflicting native schema.

Every public run identifies protocol/preset/workload, model/tokenizer/template/adapter, runtime commit/build, hardware/driver and deployment cohort. Separate native-tuned, native-portable, container, VM, installed WebOS, live ISO, browser WebGPU/WASM, mobile and remote. The user previews redaction. Trusted base-branch CI validates artifacts only; never executes contributor code. Generated data comes from accepted immutable records. Protocol-valid is not reproduced. Keep speculative stream-event and accepted-token semantics explicit.
