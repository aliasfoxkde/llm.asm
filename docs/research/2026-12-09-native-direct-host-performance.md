# Native / Direct Host performance deployment

**Reviewed:** 2026-12-09. **Status:** recommendation; no new A/B measurement or performance gain claimed.

## Terms and recommendation

**Native / Direct Host** means the inference process runs directly under a supported general host OS, built for that machine and using local CPU/accelerator drivers. It avoids extra VM/WSL2 guest, container boundary, browser sandbox or remote-inference hop.

This is not the future WebOS ISO installation. Native / Direct Host describes llm.asm deployed as a process on a general OS. Installed WebOS is a separate OS product that may run llm.asm as a native user-space provider. Neither means OS-less/kernel-mode LLM execution: the inference process still uses kernel, scheduler, memory manager and drivers.

For serious inference users, make **Native / Direct Host — Performance** the primary llm.asm optimization/benchmark lane. It provides the direct path to target compiler code, CPU ISA dispatch, memory topology, pinned/staged buffers and accelerator APIs. Do not claim a fixed speed advantage: containers often share the host kernel, and overhead depends on device passthrough, cgroups, CPU sets, storage, network and runtime. VM/WSL2 GPU paths vary. Only matched same-host experiments establish a gain.

## Deployment cohorts

| Mode | Intent | Cohort |
|---|---|---|
| Native / Direct Host tuned | Target-specific local inference | native-tuned |
| Native / Direct Host portable | General desktop/server | native-portable |
| Native headless CLI/service | Agent and automation use | native-serving |
| Container | Reproducibility/orchestration | container |
| WSL2/VM | Windows, isolation, development | virtualized |
| Installed WebOS | Future OS-owned inference | installed-webos |
| Live WebOS ISO | Hardware/installer qualification | live-iso |
| Browser WebGPU | Zero-install local compute | browser-webgpu |
| Browser WASM CPU | Browser CPU fallback | browser-wasm |
| Mobile native | Phone/edge | mobile-native |
| Remote | User-selected endpoint | remote |

## Performance engineering ladder

1. Freeze source/dirty state, executable, compiler/linker, flags, driver/firmware, OS/kernel, model/tokenizer/adapter hashes and protocol.
2. Build only for verified CPU/GPU features; keep a safe portable artifact. Do not distribute target-native-only binaries as universal.
3. Map cores, SMT, NUMA, P/E topology, cache and PCIe. Compare P-only/E-only/mixed/physical-only/SMT.
4. Test normal scheduling, affinity and cpusets first. CPU/IRQ isolation and full dynticks are opt-in, have housekeeping requirements and costs; never enable by default.
5. Measure first touch, page faults, NUMA placement, huge pages where useful, pinning, file mapping, fragmentation and KV/staging footprint.
6. Record device features, driver/runtime, PCIe, BAR, peer access, memory path, power and thermal limits. Compare copy, pinned staging, peer transfer and mapped host access.
7. Use reference oracles and profiling. Measure end-to-end; explain microbenchmarks with occupancy, bandwidth and roofline.
8. Separate burst from sustained results. Record power source, clock, temperature and throttling. Never bypass safety controls.
9. Optimize sessions, queueing, prefix reuse and concurrency only after correctness and a stable single-request baseline.
10. Include useful-result latency and deterministic task completion alongside raw tokens/sec.

### Build profiles

- portable: conservative baseline + safe runtime dispatch.
- native-tuned: target-specific codegen and validated device artifacts.
- diagnostic: extra trace/counters; headline timing only when overhead is measured.
- repro: pinned run/build and correctness checks.
- browser: separate WASM/WebGPU artifact/provider/protocol.

Every run records profile, flags and artifact digest. Automatic selection is inspectable and user-overridable.

## Matched deployment experiment

Use same physical host, model/tokenizer/adapter, prompt token IDs, context, output length, sampling, concurrency, quality gate and GPU UUID. Randomize/interleave runs, cooldown between heavy tests, one heavy workload per host. Compare native-tuned, native-portable, container with equivalent resource limits, WSL2/VM if applicable, and browser WebGPU/WASM only for a compatible browser runtime. Separate server execution from client/network latency.

Publish repetitions, median/spread, p95/p99, failure rate, quality/task delta, memory, energy/power/thermal and raw trace. Unsupported modes are recorded as unsupported, not omitted. No universal extrapolation from one system.

## Project boundaries

llm.asm is a low-level x86-64 NASM host with handwritten NVIDIA PTX. Existing docs distinguish CC8+ PTX from bounded/experimental Volta. Enumeration is not support. ARM64/mobile and Vulkan remain feasibility work; this recommendation adds no Windows/macOS/AMD/Intel/browser support claim.

## Sources

- [CUDA C++ Best Practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/).
- [Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/).
- [Linux CPU isolation](https://docs.kernel.org/admin-guide/cpu-isolation.html): IRQ/workqueue/tick isolation has constraints and housekeeping tradeoffs.
- Existing [benchmark protocol](../benchmarks/README.md) and [engineering practices](../PRACTICES.md).

**Decision:** Native / Direct Host is the primary engine performance lane; preserve convenient modes. Publish gains only after matched measurement.
