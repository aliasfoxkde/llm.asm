# P2 — GPU architecture compatibility and multi-GPU

**Phase status:** in progress (P2.1–P2.2 source inventory and read-only diagnostics complete; runtime tests remain behind target-specific safety and idle gates)
**Prerequisites:** P0 source/hardware inventory accepted; T5500 physical safety gate passed before load testing.
**Primary output:** explicit per-architecture capability matrix and measured single-/multi-GPU execution.

## Checklist

- [x] **P2.1 — Inventory current GPU kernel requirements.** The normal module has 30 PTX entries, 27 host-dispatched, with `.version 8.0` / `.target sm_80`; the PDL module switches to `.target sm_90` and uses `griddepcontrol`. The T5500 V100 (CC 7.0) cannot run the normal module, independent of its unresolved physical gate.
  **Evidence:** [kernel capability matrix](../knowledge/gpu-kernel-capability.md), [deterministic PTX scan](../history/evidence/2026-12-04-p2-1-ptx-capability-scan.json), [scanner](../../scripts/scan_ptx_capabilities.py).
- [x] **P2.2 — Improve GPU discovery diagnostics.** `scripts/gpu_inventory.py` acquires the repository GPU lock and records identity, CC, PCI IDs, memory, driver, PCIe link from PCI sysfs and `nvidia-smi`, BAR1, the static PTX-compatible candidate, and explicitly reports that no backend was selected because diagnostics never initializes CUDA. Deterministic tests cover parsing and the CC gate.
  **Evidence:** [Fedora report](../history/evidence/2026-12-04-fedora-p2-2-gpu-inventory.json), [T5500 report](../history/evidence/2026-12-04-t5500-p2-2-gpu-inventory.json), [collector](../../scripts/gpu_inventory.py), [tests](../../scripts/test_gpu_inventory.py), [work record](../history/2026-12-04-p2-2-gpu-discovery.md).
- [ ] **P2.3 — Reproduce RTX Q8/ternary baselines — blocked.** The latest 2026-12-04 16:06:14 CDT lock-held sample found 99% utilization and 15,015/16,311 MiB in use. The repository lock was available, but the GPU was not idle. The same passive refresh found `llama-server` reserving about 14.8 GiB on each T5500 V100; this was not started or stopped by this work. P0.7 also remains closed.
  **Unblock:** wait for an idle RTX and use the repository GPU lock. Do not use V100s until P0.7 is resolved and their memory is no longer occupied. **Evidence:** [latest P2.2 inventory](../history/evidence/2026-12-04-fedora-p2-2-gpu-inventory.json), [earlier gate check](../history/evidence/2026-12-04-fedora-p2-3-gate-check.txt), [latest passive gate refresh](../history/2026-12-04-gpu-gate-refresh.md).
- [ ] **P2.4 — Profile RTX kernel bottlenecks — blocked.** Profiling requires a valid P2.3 baseline and an idle, locked RTX window.
  **Unblock:** complete P2.3 first.
- [ ] **P2.5 — Prototype GPU Q4 kernel independently — blocked.** The standalone microkernel requires actual CC12.0 parity and timing validation; no safe RTX window is available.
  **Unblock:** complete P2.3 and acquire an idle, locked RTX window before adding kernels.
- [ ] **P2.6 — Determine V100 physical and driver readiness — blocked.** Driver 580.196.07 is visible, but P0.7 physical carrier/power/cooling integration is unresolved; see [vendor-backed safety assessment](../research/2026-12-04-t5500-v100-sxm2-safety.md). The existing module is also statically CC8.0+, so it is not a Volta smoke-test candidate.
  **Unblock:** verify the physical integration and design a separate CC7.0 test path before any V100 load.
- [ ] **P2.7 — Build Volta kernel smoke tests — blocked.** The current PTX module is `.target sm_80`, above V100 CC7.0, and the physical safety gate is closed.
  **Unblock:** clear P0.7 and prepare a separate minimal CC7.0-compatible test module; do not JIT the current module on V100.
- [ ] **P2.8 — Implement a Volta kernel subset — blocked.** P2.7 cannot start before physical safety is established. Preserve the existing CC8.0 path unchanged.
  **Unblock:** pass P0.7 and define the separate CC7.0 microkernel/test scope.
- [ ] **P2.9 — Establish single-V100 model execution — blocked.** The current module requires CC8.0 and P2.7/P2.8 have not passed.
  **Unblock:** pass P0.7, build and validate a distinct Volta kernel set, then test supported model shapes and quality.
- [ ] **P2.10 — Discover multi-GPU topology — partially blocked.** Passive P0 inventory records peer capability in both directions, PHB path and inactive NVLinks; peer bandwidth/latency and transfer failure behavior are unmeasured and require load tests behind P0.7.
  **Unblock:** pass P0.7 before transfer or bandwidth measurements. **Evidence:** [T5500 topology refresh](../history/evidence/2026-12-04-t5500-p0-topology-refresh.txt).
- [ ] **P2.11 — Implement independent per-GPU worker support — blocked.** Requires validated per-device execution and queue/error behavior; neither card is cleared for these tests.
  **Unblock:** pass P0.7 and validate P2.9 single-V100 execution.
- [ ] **P2.12 — Evaluate multi-GPU model partitioning — blocked.** No independent per-GPU execution or measured interconnect benefit is established.
  **Unblock:** complete P2.10 and P2.11.
- [ ] **P2.13 — Run regression and reliability tests per architecture — blocked.** CC12 runtime is blocked by P0.10; CC7 runtime is blocked by P0.7 and the need for a separate kernel path.
  **Unblock:** establish safe runtimes for both architectures, then run the prescribed reliability matrix.
- [ ] **P2.14 — Publish per-device support claims.** Update feature matrix, GPU guide and release notes without implying architecture portability from one device.
  **Acceptance:** RTX behavior remains stable; V100 is either tested or explicitly unsupported.

## References

- [Hardware architecture and compatibility constraints](../research/2026-12-03-heterogeneous-memory-residency.md)
- [Current GPU guide](../../01-qwen3-inference/GPU.md)
- [Benchmark protocol](../benchmarks/README.md)
- [Feature matrix](../FEATURES.md)
