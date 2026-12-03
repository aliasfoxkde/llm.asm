# P2 — GPU architecture compatibility and multi-GPU

**Phase status:** todo  
**Prerequisites:** P0 source/hardware inventory accepted; T5500 physical safety gate passed before load testing.  
**Primary output:** explicit per-architecture capability matrix and measured single-/multi-GPU execution.

## Checklist

- [ ] **P2.1 — Inventory current GPU kernel requirements.** Map each PTX kernel, instruction and launch path to its minimum compute capability and driver requirement.  
  **Evidence:** kernel capability matrix with source locations.
- [ ] **P2.2 — Improve GPU discovery diagnostics.** Report device identity, CC, PCI IDs, VRAM, driver, PCIe link, BAR1 and selected backend.  
  **Evidence:** machine-readable device report on Fedora and T5500.
- [ ] **P2.3 — Reproduce RTX Q8/ternary baselines.** Run existing paths on RTX 5060 Ti and compare to known project baseline with matched artifacts.  
  **Evidence:** benchmark manifest and correctness results.
- [ ] **P2.4 — Profile RTX kernel bottlenecks.** Measure compute, occupancy, register pressure, memory traffic, launch overhead and PCIe transfers.  
  **Evidence:** profiler report identifying highest-value candidates.
- [ ] **P2.5 — Prototype GPU Q4 kernel independently.** Add a reference-tested unpack/dot microkernel without changing production model loading.  
  **Evidence:** numerical parity, shape/tail tests and standalone timings on CC12.0.
- [ ] **P2.6 — Determine V100 physical and driver readiness.** Reconfirm the P0 safety gate and driver visibility before any load.  
  **Evidence:** explicit pass/block decision; no stress run on unresolved power/cooling setup.
- [ ] **P2.7 — Build Volta kernel smoke tests.** Start with minimal kernels that exercise required operations on CC7.0; identify unsupported instructions/features.  
  **Evidence:** CC7.0 test log or precise blocker.
- [ ] **P2.8 — Implement a Volta kernel subset.** Add a separate CC7.0 path; do not lower the global minimum requirement for newer kernels.  
  **Evidence:** tests on actual V100 hardware plus CPU/reference comparison.
- [ ] **P2.9 — Establish single-V100 model execution.** Integrate model loading only after the required kernel set passes; validate supported model shapes and quality.  
  **Evidence:** end-to-end single-V100 report.
- [ ] **P2.10 — Discover multi-GPU topology.** Test peer capability in both directions, PCIe path, NVLink presence, peer bandwidth/latency and driver limitations.  
  **Evidence:** topology matrix; do not assume peer access.
- [ ] **P2.11 — Implement independent per-GPU worker support.** Use explicit device ownership, queues, memory accounting and failure handling before model parallelism.  
  **Evidence:** two independent workloads on separate cards with no cross-device corruption.
- [ ] **P2.12 — Evaluate multi-GPU model partitioning.** Only if model architecture and interconnect justify it; benchmark transfer/synchronization overhead.  
  **Evidence:** measured win over one V100 or documented no-go.
- [ ] **P2.13 — Run regression and reliability tests per architecture.** Cover memory pressure, device loss, unsupported device selection and clean fallback.  
  **Evidence:** test report for CC12 and CC7 targets independently.
- [ ] **P2.14 — Publish per-device support claims.** Update feature matrix, GPU guide and release notes without implying architecture portability from one device.  
  **Acceptance:** RTX behavior remains stable; V100 is either tested or explicitly unsupported.

## References

- [Hardware architecture and compatibility constraints](../research/2026-12-03-heterogeneous-memory-residency.md)
- [Current GPU guide](../../01-qwen3-inference/GPU.md)
- [Benchmark protocol](../benchmarks/README.md)
- [Feature matrix](../FEATURES.md)
