# Deployment and cross-platform runtime architecture

**Status:** proposed; implementation deferred.

## 1. Two deployment concepts

- **Native / Direct Host:** inference process compiled for and run on a supported general host OS.
- **Installed WebOS:** distinct bootable OS installed from ISO/image media; it owns system/driver/service lifecycle and may run llm.asm as a provider.

Neither implies OS-less/kernel-mode LLM. Inference remains user space.

## 2. Layers

1. Model/runtime core: model metadata, tokenizer/config, graph/operator plan, sessions, KV, scheduler and sampling.
2. Execution providers: CPU ISA, CUDA/PTX, future Vulkan/Metal/native, WASM CPU and WebGPU.
3. Platform adapters: OS memory, thread/affinity, drivers, filesystem, discovery, synchronization.
4. Headless service: local API, session ownership, queue, authorization/lifecycle.
5. Clients: CLI, native GUI, CSR/PWA, desktop wrapper, remote UI.
6. Benchmark/provenance: capability manifest, profile identity, run schema, raw trace.
7. Future WebOS: system owns device policy and launches providers through versioned local service.

## 3. Narrow provider contract

Provisional operations: probe host capabilities; report model/operator eligibility with reasons; allocate owned memory; transfer with stream/event; launch operator; synchronize; release; expose diagnostics. Capability data describes dtype, layout, quantization, attention geometry, bounds, scratch, alignment, sync and numerical semantics.

Resolve kernels/providers during load/plan, not per token. Avoid a universal plugin framework before multiple real providers need separate lifecycle/versioning. More than one provider must pass the same conformance suite before calling a shared interface validated.

## 4. Hardware selection

Discover OS/ABI, CPU ISA/topology/NUMA, accelerators, driver/API and memory. Load model artifact identity. Resolve op/quant/KV needs. Reject incompatible providers before unsafe execution. Budget weights/KV/activations/draft buffers/workspaces/staging/concurrency. Rank only eligible paths from matching profiles. Choose deterministic fallback when no calibration exists. Explain chosen provider/device and rejected alternatives. User override allowed if feasible; no silent change of quantization, quality, context or endpoint locality.

Profile identity includes hardware fingerprint, model/adapter/tokenizer, runtime/build, driver, provider, quant/KV and workload. Extend existing formats rather than duplicate.

## 5. Feasibility matrix

| Target | Candidate | Gate |
|---|---|---|
| Linux x86-64 | scalar + safe ISA | ABI, parity, illegal-instruction safety |
| Linux NVIDIA | CUDA Driver API + PTX | exact CC/kernel/model validation |
| Linux AMD/Intel | Vulkan/vendor native | driver, extensions, subgroup, memory/sync/operators |
| Windows | CPU + supported GPU | ABI, loader, driver, lifecycle |
| macOS ARM64 | NEON + optional Metal | toolchain, Metal kernel, signing |
| Linux ARM64 | scalar/NEON/dotprod/I8MM | HWCAP, ABI, op coverage |
| Android | ARM64, optional Vulkan/QNN | exact SoC/SDK/operator/thermal evidence |
| Browser | WASM SIMD/WebGPU | limits, security, memory and separate kernels |
| Installed WebOS | Linux OS + native services | boot/install/security/support + provider integration |
| Remote | explicit server | auth, network, queue, split metrics |

This is planned scope, not current support.

## 6. Memory/concurrency

Separate logical KV/tensor identity from physical allocation/residency. Define ownership, event-fenced leases, retirement, cancellation, bounded staging and per-device budgets. Count weights, KV, scratch, speculative buffers, tables, graph workspaces and concurrency separately. Preserve provider-specific allocation/synchronization. Existing P3 memory/staging/residency plans remain authoritative.

## 7. Client/service boundary

Headless native service is stable interface for agents/clients. Keep inference and management APIs separate. Device/profile/model management requires local authorization. Browser pairs explicitly and gets least privilege; admin APIs stay unavailable by default. CLI remains first-class; GUI does not implement kernels. Browser inference is independent. Installed WebOS uses local service without requiring remote compute.

## 8. WebOS boundary

ArtCraft-WebOS owns boot chain, Linux distro/kernel/driver strategy, ISO/installer, storage/update/recovery, hardware support, permissions/policy broker, shell and system management. llm.asm owns inference operators/model runtime/memory/session/correctness/provider diagnostics.

Desired experience: install signed ISO, discover hardware and verified capabilities, keep/download models locally, run inference as local user-space service, expose opt-in agent tools/local API, safely manage resource priority and run offline. Remote/multi-node optional. Browser/PWA is alternate access, not primary OS deployment.

No source copying or coupled release cycles. Integrate via versioned capability/service contract and mock-to-real image tests.

## 9. Build/release

Separate portable native, target-tuned native, headless CLI/service, CSR assets, WASM/WebGPU providers and optional desktop packages. WebOS ISO is released by WebOS repo. Each artifact includes build manifest, source commit, supported ISA/device range, checksums, signatures and SBOM.

## 10. Acceptance

Provider contract requires fake/reference lifecycle tests, current CPU/CUDA mapping without semantic regressions, deterministic model eligibility, tested ownership/cancellation/sync, explainable unsupported paths and matched performance. WebOS additionally requires independent boot/image/security/support matrix and end-to-end evidence.
