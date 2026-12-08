# P3 — Shared host memory, lookup tables and expert residency

**Phase status:** in progress (P3.1–P3.4 complete as reusable primitives; P3.5 partially validated on V100; P3.6a exploratory V100 microbenchmark complete; P3.7a test-only async staging pipeline complete; P3.8a host-managed cache contract complete; P3.5b, P3.6b, P3.7b, P3.8b and P3.9–P3.16 remain open)
**Prerequisites:** P0 table/model inventory; CPU path validated; GPU paths independently validated on participating devices.  
**Primary output:** explicit memory manager with correct shared host backing, bounded staging and observable expert placement.

## Checklist

- [x] **P3.1 — Define memory-region contract.** Added a non-owning descriptor and serialized lifecycle API for backing, owner, per-device mappings, size, alignment, mutability, generation, pin state, in-flight references, retirement and typed errors. Deterministic C tests cover normal and rejected lifecycle transitions; the module does not allocate/map real memory or claim runtime integration.
  **Evidence:** [contract and boundary](../planning/2026-12-08-memory-region-contract.md), [API](../../shared/memory_region.h), [implementation](../../shared/memory_region.c), [tests](../../01-qwen3-inference/test_memory_region.c), and `make test-memory-region`.
- [x] **P3.2 — Define one canonical immutable table source.** Added a read-only whole-file mapping backed directly by the file, with filesystem device/inode identity and the P3.1 region lifecycle. It avoids a full heap copy; the caller retains one canonical handle per source. Tests cover exact data identity across reopen, immutable metadata, busy retirement, invalid inputs and a sparse 64 MiB mapping. No GGUF parsing, model lookup semantics, pinning, GPU mapping or runtime integration is claimed.
  **Evidence:** [P3.2 design/boundary](../planning/2026-12-08-readonly-file-region.md), [API](../../shared/readonly_file_region.h), [implementation](../../shared/readonly_file_region.c), [tests](../../01-qwen3-inference/test_readonly_file_region.c), and `make test-readonly-file-region`.
- [x] **P3.3 — Prototype CPU row lookup.** Implemented caller-supplied Qwen4 PLE metadata validation, exact unsigned hash/index calculation, EOS/missing-history normalization, and const raw-row extraction against the canonical file mapping. The selected Qwen4-35B-A3B GGUF metadata and source formula are pinned; the implementation does not parse GGUF or decode BF16. Synthetic tests and an independent Python formula oracle pass. A bounded read of one actual 256-byte row matched an independent `gguf-py` checksum.
  **Evidence:** [source/formula/metadata research](../research/2026-12-08-qwen4-ple-lookup-contract.md), [API](../../shared/qwen4_ple.h), [implementation](../../shared/qwen4_ple.c), [tests](../../01-qwen3-inference/test_qwen4_ple.c), [validation transcript](../history/evidence/2026-12-08-p3-3-qwen4-ple/validation.txt), and `make test-qwen4-ple`.
- [x] **P3.4 — Add bounded pinned staging allocator.** Added an aligned reusable pool with byte/slot limits, generation-tagged leases, peak registered-byte telemetry and retryable cleanup. Fake-backend tests cover reuse, caps and failure paths. A test-only CUDA Driver API backend passed one 4 KiB registration and 512-byte H2D/D2H parity run on the UUID-selected T5500 GPU1, then unregistered and released it. This is a staging-copy check, not direct mapped-host access or inference integration.
  **Evidence:** [pool design and CUDA constraints](../planning/2026-12-08-pinned-staging-pool.md), [API](../../shared/pinned_staging_pool.h), [implementation](../../shared/pinned_staging_pool.c), [fake-backend tests](../../01-qwen3-inference/test_pinned_staging_pool.c), [bounded CUDA test](../../01-qwen3-inference/test_pinned_staging_cuda.c), [validation transcript](../history/evidence/2026-12-08-p3-4-pinned-staging-pool/validation.txt), and `make test-pinned-staging-pool`.
  - [x] **P3.4a — Implement backend-neutral bounded pool lifecycle.**
  - [x] **P3.4b — Validate test-only CUDA registration/copy/unregister on T5500 GPU1.** Limited to 4 KiB registration and 512-byte synchronous parity under the exclusive lock. P0.7 still blocks sustained/dual-GPU load.
- [ ] **P3.5 — Map host backing to each supported GPU.** Partial: P3.5a verifies a read-only file mapping can be registered and read through the device alias on the UUID-selected T5500 V100; CPU and GPU matched all 4 KiB. The region tracks its device mapping and blocks close until unmap. RTX parity is pending P0.10, so cross-system acceptance remains open.
  **Evidence:** [CUDA flag/capability research](../research/2026-12-08-cuda-mapped-readonly-host-pages.md), [mapping lifecycle tests](../../01-qwen3-inference/test_readonly_file_region.c), [GPU test](../../01-qwen3-inference/test_pinned_staging_cuda.c), [T5500 validation transcript](../history/evidence/2026-12-08-p3-5a-v100-host-mapping/validation.txt), and `make test-readonly-file-region`.
  - [x] **P3.5a — Validate one mapped read-only host file on T5500 V100 GPU1.** Bounded 4 KiB synthetic source and exact CPU/GPU byte parity.
  - [ ] **P3.5b — Validate mapping parity on the RTX target.** Requires the P0.10 route and idle gate.
- [ ] **P3.6 — Benchmark direct mapped-host reads.** Partial: P3.6a provides bounded synthetic V100 comparisons; complete acceptance still needs quiet-host repeats and supported-device coverage.
  **Evidence:** [P3.6a report](../history/2026-12-08-p3-6a-v100-mapped-read-benchmark.md), [raw transcript and manifest](../history/evidence/2026-12-08-p3-6a-v100-mapped-read-benchmark/), plus the still-open P3.6b repeat.
  - [x] **P3.6a — Establish exploratory V100 microbenchmark and parity checks.** Three deterministic access patterns, raw samples, mapped and gather-plus-H2D output parity, warm-up, UUID/lock isolation and bounded 8 MiB table. Results are provisional because the CPU pilot shares physical cores; synthetic throughput is not a model baseline.
  - [ ] **P3.6b — Repeat under a quiet host and compare supported target devices.** Wait for the T5500 CPU pilot to release CPUs 0–5; RTX measurements also require P0.10. Preserve raw per-run measurements and compare against representative model-derived query traces before making policy decisions.
- [ ] **P3.7 — Implement CPU gather plus async batched H2D.** Partial: P3.7a validates a bounded test-only double-buffered V100 pipeline; runtime integration and measured overlap remain open.
  **Evidence:** [P3.7a report](../history/2026-12-08-p3-7a-v100-async-staging.md), [raw transcript and manifest](../history/evidence/2026-12-08-p3-7a-v100-async-staging/), and the still-open P3.7b integration task.
  - [x] **P3.7a — Validate bounded asynchronous staging lifetime and parity on V100.** Two registered slots and non-blocking streams submit four H2D batches before waiting for the corresponding completion event; a lease remains active through its fence. Exact staged row bytes and kernel checksums match the CPU source. This proves bounded queue/lifetime correctness, not measured copy/compute overlap.
  - [ ] **P3.7b — Integrate async staging with the inference/runtime path.** Keep leases until transfer completion, provide backpressure and cancellation cleanup, and validate representative table rows plus repeated end-to-end parity. Measure overlap only after the CPU pilot ends; do not enable automatically without a repeated workload win.
- [ ] **P3.8 — Implement per-GPU hot-row cache.** Partial: P3.8a provides a thread-safe host manager and fake-backend tests for per-device slot metadata; actual CUDA residency and runtime query integration remain open.
  **Evidence:** [P3.8a report](../history/2026-12-08-p3-8a-hot-row-cache-contract.md), [raw test evidence](../history/evidence/2026-12-08-p3-8a-hot-row-cache-contract/), [API](../../shared/hot_row_cache.h), and [implementation](../../shared/hot_row_cache.c).
  - [x] **P3.8a — Define and validate per-device cache identity, leases, metrics and eviction contract.** Collision-safe `(key, version)` lookup, LRU/LFU selection, frequency/recency counters, in-flight protection, failure retry and concurrent callers pass deterministic fake-backend tests and sanitizers.
  - [x] **P3.8a.1 — Audit and harden individual lease release.** A copied lease could previously decrement a sibling caller's reference. Added a configured active-lease capacity and unique active lease IDs; regression coverage proves a copied released lease cannot make its still-leased slot evictable. **Evidence:** [audit correction report](../history/2026-12-08-p3-8a-lease-audit-correction.md), [validation transcript](../history/evidence/2026-12-08-p3-8a-lease-audit-correction/validation.txt).
  - [ ] **P3.8b — Add a CUDA cache backend and connect it to model row lookup.** Requires a Qwen4 inference call site, async transfer lifetime integration and model-derived traces. Validate real device slots, key-to-slot lookup, replacement, failure recovery and matched end-to-end output before enabling any policy.
- [ ] **P3.9 — Compare table access policies.** Direct mapped reads vs gather/stage vs cache, with workload-specific hit-rate and batch sweeps.  
  **Evidence:** decision supported by benchmark evidence on both systems where supported.
- [ ] **P3.10 — Define expert residency metadata.** Track expert location, size, quantization, load state, in-flight references and eviction priority.  
  **Evidence:** state-machine tests and diagnostic output.
- [ ] **P3.11 — Keep GPU-resident experts local.** Have CPU route/dispatch work to the GPU without copying expert weights to host memory solely for dispatch.  
  **Evidence:** telemetry confirms no unnecessary VRAM-to-host weight copy; output matches reference.
- [ ] **P3.12 — Execute host-resident experts on CPU.** Implement CPU execution only for weights that are actually host-accessible.  
  **Evidence:** expert-level parity and CPU performance measurements.
- [ ] **P3.13 — Add cold expert staging and promotion.** Load from NVMe to host, optionally transfer to GPU; bound cache and in-flight loads.  
  **Evidence:** load/evict behavior, backpressure and clean OOM tests.
- [ ] **P3.14 — Prototype concurrent CPU/GPU expert execution.** Dispatch different independent experts to distinct execution resources and combine outputs correctly.  
  **Evidence:** correctness plus repeated end-to-end improvement over best single-backend execution.
- [ ] **P3.15 — Add failure/backpressure safety.** Handle device loss, transfer failure, cancelled request, cache pressure and pinned-memory exhaustion.  
  **Evidence:** fault-injection tests; no leaked references, hangs or session corruption.
- [ ] **P3.16 — Keep experimental policies opt-in.** Expose manual placement and diagnostic output before automatic policies.  
  **Acceptance:** no policy becomes default without a repeatable quality-preserving workload win.

## References

- [Heterogeneous memory architecture](../research/2026-12-03-heterogeneous-memory-residency.md)
- [CPU/GPU execution research](../research/2026-12-03-cpu-quant-hybrid.md)
- [Benchmark protocol](../benchmarks/README.md)
