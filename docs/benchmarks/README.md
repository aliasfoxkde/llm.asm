# Benchmark protocol

## Principles

- Compare like with like: identical model files, prompt tokens, context, output length, sampling, warm-up, concurrency and hardware state.
- Measure the full request, not only a favorable microkernel.
- Keep CPU-only, GPU-only and hybrid results separate.
- Repeat runs and report median plus spread; preserve raw output.
- Run quality checks alongside speed tests.
- Record failures and OOMs. Do not silently omit them.

## Required manifest

Each benchmark run should emit a machine-readable JSON manifest with:

- run ID, timestamp, git commit, dirty-tree state, build flags and binary hash;
- OS/kernel, CPU model/ISA/topology, allowed CPU set, RAM/NUMA;
- GPU model, compute capability, VRAM, driver/runtime versions;
- model architecture/config revision, tokenizer/template revision;
- model and adapter file hashes, GGUF tensor inventory and quantization;
- KV format/context, DFlash2 model/config/draft length if enabled;
- execution backend, CPU threads, CPU affinity, GPU batch, active sequences and scheduler policy;
- prompt dataset/hash, prompt token count, generated token count, sampling parameters;
- warm-up count, measured repetitions, duration and thermal/power notes.

## Metrics

| Metric | Definition |
|---|---|
| Prefill tok/s | Prompt tokens processed per second |
| Decode tok/s | Generated tokens per second, reported per sequence and aggregate |
| Aggregate throughput | Sum of completed output tokens across concurrent sessions / wall time |
| TTFT | Request start to first generated token |
| Useful-result latency | Request start to first validated usable result, where measurable |
| Tail latency | p95/p99 request or inter-token latency |
| CPU utilization | Per-core and aggregate utilization |
| Host memory | RSS, mapped model bytes, page faults and peak RAM |
| GPU memory | Allocated/reserved VRAM and peak VRAM |
| GPU utilization | SM activity and memory utilization where available |
| PCIe traffic | Host-to-device and device-to-host bytes/time |
| Expert cache | Hit/miss, load/eviction counts, resident bytes |
| Speculation | Draft tokens, accepted tokens, acceptance distribution and net speedup |
| Quality | Logit error, cosine/KL, perplexity and task-level correctness as appropriate |

## Test matrix

Start small and expand only after correctness:

1. CPU Q8 baseline at 1, 2, 4, 8 and hardware-appropriate thread counts.
2. CPU Q4_0 at the same thread counts.
3. CPU Q4_K and Q5/Q6 only after kernels are validated.
4. GPU Q8 baseline across selected context lengths and concurrency levels.
5. GPU quantized variants only after explicit format support exists.
6. CPU-only versus GPU-only versus hybrid at matched workloads.
7. Repeat at short, medium and long contexts.
8. Run single-session and multi-session tests separately.

## Anti-artifact controls

- Pin or record CPU affinity and cgroup quotas.
- Record clocks, thermals and power limits; allow cooldown between long runs.
- Distinguish cold storage reads, warm page cache, and warm model/cache state.
- Ensure each candidate generates the same number of tokens or use a fixed token-ID workload.
- Avoid comparing different tokenizer or chat-template behavior.
- Use enough repetitions to expose variance.
- Preserve failed runs and benchmark logs.
