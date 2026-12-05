# Engram artifact, memory, and benchmark contract

## 1. Scope

This contract is for Qwen4-compatible Engram artifacts and future compatible auxiliary tables. It does not define a generic arbitrary key-value store and does not assert current llm.asm support.

## 2. Required manifest

Every Engram artifact must have a sidecar manifest containing:
- schema_version;
- artifact_id and immutable source revision;
- base_model_id, base_model_revision and base_model_hash;
- architecture_id and compatibility version;
- tokenizer_id/revision/hash;
- table row count and value width;
- n-gram order/hash/index algorithm and version;
- projection/gating tensor identities and compatibility;
- quantization format, block size, scale/zero-point layout;
- shard names, byte sizes and SHA-256;
- source precision and conversion tool/version;
- training/distillation dataset and provenance identifiers;
- license/usage restrictions;
- expected lookup semantics and test-vector version.

The runtime must reject mismatched model, tokenizer, table dimensions, hash/index version or projection contract. Unknown metadata must not be silently ignored when it changes interpretation.

## 3. Artifact classes

| Class | Changes logical table? | Intended use |
|---|---|---|
| Native precision | No | BF16/Q8/Q5/IQ4 comparison |
| Storage-compressed | No, lossless decode semantics | Archive/download footprint |
| Quantized | Same row/index layout; approximate values | Memory/quality trade-off |
| Capacity-reduced | Yes | Requires trained remap/distillation |
| Auxiliary | Adds a new lookup path | Research architecture |
| Residency cache | No | Working-set optimization |

Keep the canonical reference artifact immutable. Derived variants must record parent artifact hash.

## 4. Memory planner accounting

For every run, record:
- model weights by tensor/quant type and placement;
- Engram total bytes, mapped bytes, resident bytes and GPU cache bytes;
- KV cache and recurrent/convolution state;
- draft/speculator weights and state;
- activation/workspace/graph allocations;
- CUDA context/driver and allocator overhead;
- CPU RSS, peak RSS, VRAM allocated/reserved/free;
- disk bytes, page-cache bytes where observable;
- prefetch buffers and pinned memory;
- concurrent sessions and shared mappings.

Do not count virtual address space as resident memory. Do not count Android virtual RAM as physical DRAM. Do not report file size as runtime memory.

## 5. Lookup/cache telemetry

Record per run:
- lookup count and rows/request;
- unique rows and frequency histogram;
- hot/cold distribution;
- cache hit/miss/eviction;
- transfer bytes and transfer latency;
- SSD read bytes, random I/O and page faults;
- lookup p50/p95/p99;
- synchronization/warp divergence;
- end-to-end prefill/decode and task quality.

Frequency and semantic importance must be treated separately.

## 6. Benchmark protocol

### Frozen environment
- GPU/CPU/SoC model, RAM, VRAM, storage, OS, kernel, driver, firmware;
- exact repo commit and build flags;
- CUDA/PTX/assembler/toolchain versions;
- model and Engram immutable revisions + hashes;
- tokenizer/template/sampling config;
- context and prompt dataset hash;
- temperature/top-p/top-k/seed/repetition settings;
- batch/session/worker/stream counts;
- power mode, clocks, temperature, warmup and thermal state.

### Baselines
Always retain:
1. native full-precision model + native Engram reference;
2. current production-supported model path;
3. same quantized model with reference Engram;
4. same model with each Engram variant;
5. no-Engram ablation if architecture permits and output semantics remain valid.

### Metrics
- artifact bytes / installed footprint;
- cold and warm load time;
- TTFT and prefill tokens/sec;
- decode tokens/sec (single stream);
- aggregate tokens/sec (multi-session separately);
- p50/p95/p99 inter-token latency;
- lookup latency and cache hit rate;
- CPU RSS / peak RSS / VRAM / disk I/O;
- KLD, perplexity and top-1 agreement;
- factual accuracy, knowledge probes, coding/agent task success;
- energy per token and per completed task;
- useful tasks/minute and quality per GB.

### Quality gates
- Bit-exact where operation order is intended to remain identical.
- Tolerance plus reference comparison for altered floating-point arithmetic.
- KLD/PPL and task suites for quantization/knowledge changes.
- Held-out evaluation for any distillation or RL.
- No benchmark promotion on a single lucky run. Use interleaved A/B, repeated trials, medians and variance.
- Report failures and near misses.

## 7. Required benchmark output

Each experiment emits:
- `manifest.json`;
- `environment.json`;
- `commands.txt`;
- raw logs and per-prompt results;
- summary CSV/JSON;
- correctness report;
- model/Engram checksums;
- plots only when useful;
- decision: promote, repeat, defer, reject.

No weights, private data or raw conversations in Git. Commit compact manifests and reproducible scripts; store large results outside the repository and link their immutable location.

