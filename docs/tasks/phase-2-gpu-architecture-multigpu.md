# P2 — GPU architecture compatibility and multi-GPU

**Phase status:** in progress (P2.1–P2.2 inventory and read-only diagnostics complete; P2.7 CC7.0 smoke passed; P2.8 source audit complete; P2.15 GPU memory/throughput strategy research complete; bounded upstream Qwen4 GPU1 reference runs exist; `llm.asm` has no CC7 backend or Qwen4 model path)
**Prerequisites:** P0 source/hardware inventory accepted; preserve per-device idle/lock checks and the configured power cap. T5500 permits bounded single-GPU1 tests by user authorization; sustained stress and dual-GPU tests remain physically gated.
**Primary output:** explicit per-architecture capability matrix and measured single-/multi-GPU execution.

## Checklist

- [x] **P2.1 — Inventory current GPU kernel requirements.** The normal module has 30 PTX entries, 27 host-dispatched, with `.version 8.0` / `.target sm_80`; the PDL module switches to `.target sm_90` and uses `griddepcontrol`. The T5500 V100 (CC 7.0) cannot run the normal module. The host now checks the selected visible device's CC before context retention/module JIT and reports unsupported capability; the guard was run on physical GPU1. It does not implement a Volta backend.
  **Evidence:** [kernel capability matrix](../knowledge/gpu-kernel-capability.md), [deterministic PTX scan](../history/evidence/2026-12-04-p2-1-ptx-capability-scan.json), [V100 guard validation](../history/2026-12-08-gpu-route-audit.md), [scanner](../../scripts/scan_ptx_capabilities.py).
- [x] **P2.2 — Improve GPU discovery diagnostics.** `scripts/gpu_inventory.py` acquires the repository GPU lock and records identity, CC, PCI IDs, memory, driver, PCIe link from PCI sysfs and `nvidia-smi`, BAR1, the static PTX-compatible candidate, and explicitly reports that no backend was selected because diagnostics never initializes CUDA. Deterministic tests cover parsing and the CC gate.
  **Evidence:** [Fedora report](../history/evidence/2026-12-04-fedora-p2-2-gpu-inventory.json), [T5500 report](../history/evidence/2026-12-04-t5500-p2-2-gpu-inventory.json), [collector](../../scripts/gpu_inventory.py), [tests](../../scripts/test_gpu_inventory.py), [work record](../history/2026-12-04-p2-2-gpu-discovery.md).
- [ ] **P2.3 — Reproduce RTX Q8/ternary baselines — blocked.** Two fresh lock-held passive samples at 2026-12-04 23:23:51 and 23:24:15 CDT found the RTX 5060 Ti at 100% utilization and 15,015/16,311 MiB used. No CUDA context, module load, or kernel launch occurred.
  **Unblock:** wait for an idle RTX and use the repository GPU lock. This RTX gate does not block the user's separately authorized bounded, single-GPU1 T5500 tests. **Evidence:** [fresh passive inventory](../history/evidence/2026-12-05-fedora-p2-3-gate-refresh.json), [P2.3 refresh report](../history/2026-12-05-p2-3-gate-refresh.md), [prior gate report](../history/2026-12-04-gpu-gate-refresh.md).
- [ ] **P2.4 — Profile RTX kernel bottlenecks — blocked.** Profiling requires a valid P2.3 baseline and an idle, locked RTX window.
  **Unblock:** complete P2.3 first.
- [ ] **P2.5 — Prototype GPU Q4 kernel independently — blocked.** The standalone microkernel requires actual CC12.0 parity and timing validation; no safe RTX window is available.
  **Unblock:** complete P2.3 and acquire an idle, locked RTX window before adding kernels.
- [ ] **P2.6 — Determine V100 physical and driver readiness — partially evidenced.** Driver 580.196.07 and upstream llama.cpp CC7.0 execution are confirmed by P0.19d. The user authorizes bounded single-GPU1 testing under the existing 150 W setting; one prior `dmon` sample reported 188 W while `nvidia-smi` reported the configured limit. Carrier/PSU/cabling evidence remains open and prevents sustained stress and dual-GPU testing. The current `llm.asm` module remains CC8.0+.
  **Unblock:** preserve the cap and single-GPU scope, and collect exact physical integration evidence. See [P0.19d report](../history/2026-12-06-qwen4-t5500-gpu1-baseline.md) and [safety assessment](../research/2026-12-04-t5500-v100-sxm2-safety.md).
- [x] **P2.7 — Build Volta kernel smoke tests.** Added a separate PTX 6.0 / `.target sm_70` test with a one-CTA unsigned-vector add. On physical GPU1, the Driver API selected PCI `0000:04:00.0` at CC7.0, JIT-loaded and launched the kernel, and matched all 16 expected results. The configured cap remained 150 W; after the launch GPU1 returned to 0 MiB/0%, 25.92 W and 41°C. GPU0 remained untouched. This bounded smoke does not load the production sm_80 module or establish model execution.
  **Evidence:** [P2.7 report](../history/2026-12-08-p2-7-volta-smoke.md), [raw result/build command](../history/evidence/2026-12-08-p2-7-volta-smoke/), [smoke PTX](../../shared/volta_smoke.ptx), [host harness](../../01-qwen3-inference/test_volta_ptx_smoke.c), and [`gpu-volta-smoke` Make target](../../Makefile).
- [ ] **P2.8 — Implement a Volta kernel subset — source audit complete; first inference operator pending.** Keep the existing CC8.0 path unchanged. The standalone CC7.0 toolchain and one-operation smoke pass. The current Qwen3 loader/format is the initial support boundary; Qwen4 still has no project loader/runtime. An architecture-specific entry table is required, the DP4A ternary matvec is a plausible first candidate, and CC7.5/8.0 MMA/`ldmatrix` entries must stay out of a V100 image.
  **Next atomic work:** validate the DP4A ternary matvec in a separate CC7.0 module against an independent deterministic oracle and make host dispatch resolve only the selected backend's functions.
  **Evidence:** [source/compatibility audit](../research/2026-12-08-volta-subset-implementation-audit.md), [P2.7 smoke report](../history/2026-12-08-p2-7-volta-smoke.md), and [capability matrix](../knowledge/gpu-kernel-capability.md).
- [ ] **P2.9 — Establish single-V100 `llm.asm` model execution — blocked.** P0.19d proves only upstream llama.cpp partial offload; the current module requires CC8.0 and P2.7/P2.8 have not passed.
  **Unblock:** pass P0.7, build and validate a distinct Volta kernel set, then test supported model shapes and quality.
- [ ] **P2.10 — Discover multi-GPU topology — partially blocked.** Passive P0 inventory records peer capability in both directions, PHB path and inactive NVLinks; peer bandwidth/latency and transfer failure behavior are unmeasured and require load tests behind P0.7.
  **Unblock:** pass P0.7 before transfer or bandwidth measurements. **Evidence:** [T5500 topology refresh](../history/evidence/2026-12-04-t5500-p0-topology-refresh.txt).
- [ ] **P2.11 — Implement independent per-GPU worker support — blocked.** Requires validated per-device execution and queue/error behavior; neither card is cleared for these tests.
  **Unblock:** pass P0.7 and validate P2.9 single-V100 execution.
- [ ] **P2.12 — Evaluate multi-GPU model partitioning — blocked.** No independent per-GPU execution or measured interconnect benefit is established.
  **Unblock:** complete P2.10 and P2.11.
- [ ] **P2.13 — Run regression and reliability tests per architecture — blocked.** CC12 runtime is blocked by P0.10; the `llm.asm` CC7 path is blocked by the missing separate Volta kernel set. Bounded upstream CC7 reference runs do not validate this backend.
  **Unblock:** establish safe runtimes for both architectures, then run the prescribed reliability matrix.
- [ ] **P2.14 — Publish per-device support claims — blocked pending runtime evidence.** The feature matrix and GPU guide identify CC12 as a static-compatible target and V100 CC7 as unsupported by the current sm_80 path. RTX runtime behavior cannot be called stable while P0.10/P2.3 remain blocked; no V100 test is safe or architecture-compatible.
  **Unblock:** complete a controlled RTX baseline/regression under P2.3 and retain the V100 unsupported status until a separately gated CC7 backend is implemented and tested.
- [x] **P2.15 — Research an architecture-aware GPU memory/throughput optimization strategy.** Primary CUDA/CUTLASS guidance and current llama.cpp/Tinygrad sources were audited for coalescing, quantized tiles, shared-memory reuse, cache behavior, architecture-specific async pipelines, fusion, profiling and quality gates. The plan separates CC7 Volta, CC12 RTX, and Hopper-only features and preserves the current hardware/runtime gates.
  **Prerequisites:** source research only; no GPU execution. **Acceptance:** evidence-backed strategy covers both target architectures, distinguishes global/L2/shared memory and decode/prefill reuse, specifies correctness/profiling/benchmark order, and states unresolved safety/runtime gates. No kernel implementation or support claim. **Met.**
  **Evidence:** [GPU kernel memory and throughput strategy](../research/2026-12-05-gpu-kernel-memory-throughput-strategy.md), [P2.15 work record](../history/2026-12-05-p2-15-ai-work.md).
  **Boundary:** planning only; no CUDA code compiled or tested and no GPU benchmark ran.
  **Next gated execution:** P2.3 RTX baseline after P0.10 confirms an idle, locked RTX. Bounded upstream GPU1 reference work is allowed under the existing cap; do not perform sustained stress or dual-GPU tests before the physical PSU/carrier/wiring evidence is reconciled. Do not start a Volta kernel path before the separate CC7.0 smoke design is reviewed.


## References

- [Hardware architecture and compatibility constraints](../research/2026-12-03-heterogeneous-memory-residency.md)
- [Current GPU guide](../../01-qwen3-inference/GPU.md)
- [Benchmark protocol](../benchmarks/README.md)
- [Feature matrix](../FEATURES.md)
