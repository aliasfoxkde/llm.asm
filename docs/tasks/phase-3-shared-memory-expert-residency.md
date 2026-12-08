# P3 — Shared host memory, lookup tables and expert residency

**Phase status:** in progress (P3.1 contract prototype complete; P3.2–P3.16 remain todo)
**Prerequisites:** P0 table/model inventory; CPU path validated; GPU paths independently validated on participating devices.  
**Primary output:** explicit memory manager with correct shared host backing, bounded staging and observable expert placement.

## Checklist

- [x] **P3.1 — Define memory-region contract.** Added a non-owning descriptor and serialized lifecycle API for backing, owner, per-device mappings, size, alignment, mutability, generation, pin state, in-flight references, retirement and typed errors. Deterministic C tests cover normal and rejected lifecycle transitions; the module does not allocate/map real memory or claim runtime integration.
  **Evidence:** [contract and boundary](../planning/2026-12-08-memory-region-contract.md), [API](../../shared/memory_region.h), [implementation](../../shared/memory_region.c), [tests](../../01-qwen3-inference/test_memory_region.c), and `make test-memory-region`.
- [ ] **P3.2 — Define one canonical immutable table source.** Support a file-backed mapping or equivalent host allocation; avoid full heap copies and duplicate canonical tables.  
  **Evidence:** open/close/reopen tests and data identity checks.
- [ ] **P3.3 — Prototype CPU row lookup.** Implement the exact model's hash/index and row extraction against the canonical source.  
  **Evidence:** known-vector tests against model/reference implementation.
- [ ] **P3.4 — Add bounded pinned staging allocator.** Handle alignment, registration limits, pool reuse, failure and cleanup.  
  **Evidence:** allocation/registration tests and peak pinned-byte telemetry.
- [ ] **P3.5 — Map host backing to each supported GPU.** Verify CPU plus each device reads identical immutable test data through that device's own mapping.  
  **Evidence:** multi-GPU mapping/parity test and capability fallback.
- [ ] **P3.6 — Benchmark direct mapped-host reads.** Use representative lookup randomness and locality; measure per-GPU remote-read latency and bandwidth.  
  **Evidence:** raw microbenchmark and end-to-end comparison.
- [ ] **P3.7 — Implement CPU gather plus async batched H2D.** Reuse pinned buffers, bounded queues and explicit completion fences.  
  **Evidence:** row-parity test, transfer telemetry and overlap correctness.
- [ ] **P3.8 — Implement per-GPU hot-row cache.** Track key, row, version, frequency, hit/miss, eviction and in-flight use.  
  **Evidence:** cache tests for collision, eviction, concurrency and correctness.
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
