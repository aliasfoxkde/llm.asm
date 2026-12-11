# ARM64, Android and low-power mobile inference feasibility

**Date:** 2026-12-04  
**Status:** research / future scope proposal; no implementation validated  
**Targets:** Linux AArch64 generally; Android arm64-v8a specifically; initial handset feasibility target is a 2025 Motorola Moto G Stylus 5G reported as Snapdragon 6 Gen 3 (SM6475-AB), Adreno 710, 8 GB physical RAM plus 8 GB virtual memory.

## Executive summary

ARM64 is a sensible long-term extension from workstation/server inference toward low-power edge inference. Add it as a separate architecture backend behind stable engine interfaces; do not try to make x86 NASM kernels compile on ARM.

Recommended order:
1. Preserve architecture-neutral boundaries for model metadata, tensor semantics, quantization descriptors, scheduling, memory ownership and serving.
2. Establish portable AArch64 CPU correctness and baseline on Linux.
3. Add NEON and runtime feature detection; enable dot-product/I8MM only when actually advertised.
4. Bring up Android NDK arm64-v8a CPU inference.
5. Evaluate Adreno Vulkan and Qualcomm QNN/Hexagon independently.
6. Only after local inference is reliable, build a user-controlled Android service exposing an authenticated local API.
7. Measure sustained throughput, physical memory, power and thermal behavior.

P6 is downstream of P0–P5. Interface hygiene can influence earlier architecture, but ARM implementation must not become a competing critical path.

## Target hardware facts and unknowns

Qualcomm's official Snapdragon 6 Gen 3 page lists a 64-bit Kryo CPU, Adreno GPU, Hexagon processor, HVX, Hexagon scalar accelerator, OpenCL 2.0 and Vulkan 1.1. These platform facts do not prove the exact handset's CPU microarchitecture, optional ARM instructions, Android driver quality, NPU delegation support or sustained throughput.

The target phone is user-reported as SM6475-AB with Adreno 710, 8 GB physical RAM and 8 GB virtual RAM. Verify exact handset SKU/OEM build, CPU topology and HWCAP/HWCAP2, Vulkan device/extensions, memory pressure, NDK and thermal behavior. Virtual memory/swap is not physical RAM and must not be counted as resident model memory.

| Dimension | Current understanding | Required validation |
|---|---|---|
| CPU | AArch64 / 64-bit Kryo family | Exact cores, clusters, clocks, HWCAP/HWCAP2, dotprod/I8MM |
| SIMD | NEON expected on AArch64 | Runtime detection and kernel parity |
| GPU | Adreno 710 reported | Vulkan device, extensions, compute, limits, heaps and sustained thermals |
| NPU/DSP | Hexagon capability advertised | Exact SM6475 support, QNN SDK, HTP target and operator coverage |
| RAM | 8 GB physical reported | Available RAM after OS, model/KV/context and staging budget |
| Storage | 256 GB reported | Model load time, available space and thermal behavior |
| OS | Android 14 reported | Exact API, NDK and service policy |
| Network | Wi-Fi 6/6E family capability | Actual handset LAN throughput, latency and sleep behavior |

## Architecture recommendation

### Portable core and backend contracts

Keep model/container parsing, tokenizer/chat template, tensor descriptors, quantization metadata, graph semantics, session/KV policy, sampling, scheduling, memory ownership, HTTP API and authentication independent from ISA-specific kernels.

Each backend declares supported ISA/features, dtypes, quantization formats, operator coverage, alignment, memory model, threading, minimum runtime and driver. Unsupported operations fail clearly or use a verified fallback. Keep optimized x86/NASM and PTX where useful; add AArch64/NEON in separate modules. A portable scalar/reference implementation is the correctness oracle, not necessarily the fastest path.

### AArch64 CPU

- Begin with conservative AArch64 baseline and known-correct scalar/reference path.
- Add NEON kernels for measured bottlenecks: quantized dot products, matrix/vector operations and normalization.
- Query runtime CPU features through Linux HWCAP/HWCAP2 and Android facilities; optional kernels must be separately compiled and safely dispatched.
- Dot-product and I8MM are optional tiers, never unconditional flags.
- Measure big/little cluster topology, affinity, scheduling, memory bandwidth and thermal throttling.
- Validate packing, dequantization, alignment, tails, overflow and numerical tolerances against independent references.
- Keep model/container formats portable; backend-specific packing must be explicitly versioned.

### Android CPU, GPU and NPU

**CPU first.** ExecuTorch documents Android AAR integration, arm64-v8a support and XNNPACK as a maximum-compatibility starting point, followed by hardware-specific backends. This is evidence of a viable Android CPU-first deployment ecosystem, not a requirement to embed ExecuTorch in llm.asm.

**Adreno/Vulkan.** Qualcomm lists Vulkan 1.1 for Snapdragon 6 Gen 3. Probe the actual handset's Vulkan loader, extensions, queue families, storage-buffer limits, shader compiler, memory heaps and thermal behavior. An API version does not prove required kernels or precision modes are available or performant.

**Qualcomm Hexagon/QNN.** Qualcomm AI Engine Direct (QNN) exposes Qualcomm CPU, Adreno and Hexagon paths. ExecuTorch's Qualcomm backend requires the target SoC to appear in its supported chipset enumeration; documented Android examples include higher-end SoCs such as SM8550 and SM8450. This does not establish SM6475 support. Treat QNN/HTP as research until exact chipset, HTP architecture, SDK version, model export and operator coverage are verified.

Prefer maintained vendor integrations such as QNN where supported, Vulkan and portable CPU kernels. Avoid making deprecated/legacy Android acceleration interfaces the strategic foundation; recheck ecosystem status when P6 begins.

## Phone as a dedicated local inference server

A plugged-in phone on a trusted LAN could be a useful small edge node, not a workstation replacement.

Potential roles:
- Small quantized language models in the 1–3B class, subject to measured physical memory and quality.
- Embeddings, reranking, classification, extraction, lightweight routing and short background jobs.
- Low-volume local OpenAI-compatible endpoint for lab/household clients.
- Delegated overflow work only when network and coordination costs justify it.

Budget physical RAM for Android, app/runtime, weights, KV cache, activations, tokenizer, staging and fragmentation. Swap may increase apparent capacity but can severely degrade latency and is not physical model memory. Do not assume large models, long contexts or high concurrency will fit.

### Android lifecycle and service requirements

Android is not a headless Linux host. Background execution limits, Doze, App Standby and OEM battery management can suspend CPU/network work or terminate background services. Any always-available service needs an explicitly user-started, policy-compliant foreground service, visible notification, lifecycle controls, recovery behavior and clear shutdown. Never promise uninterrupted service when OS/OEM policies can stop it.

The service must:
- Bind to LAN only when explicitly enabled; never expose an unauthenticated public listener.
- Require generated credentials or pairing; support revocation, rate limits and one-tap stop.
- Use TLS on untrusted networks; at minimum enforce LAN scope and strong per-client authentication.
- Expose health, model inventory, capability, memory and thermal status.
- Bound request queues, context and concurrency; support idle unload and graceful cancellation.
- Reduce or stop load at thermal/battery thresholds, especially when unplugged, unless explicitly overridden.
- Test screen-off, Doze, battery saver, restricted-app state, Wi-Fi sleep/roaming, OEM task management and reboot.
- Verify model hashes and storage before load/update.

Normal deployment should not require root or a custom ROM.

## Energy and performance objectives

Primary mobile metric: useful completed output tokens per joule. Also record:
- Sustained decode and prefill after thermal stabilization.
- Time-to-first-token, p50/p95 latency and completion rate.
- Peak/steady RAM, model load, KV usage and memory pressure.
- Battery drain or wall power, temperature and throttling.
- Quality/perplexity/task accuracy at exact quantization/context.
- Wi-Fi throughput, request latency and screen-off availability.

Potential policies: max-throughput, balanced, energy-saver, quiet/low-thermal and plugged-in-server. These are objective weights plus hard safety constraints, not arbitrary fixed clocks or quant mappings. Use hysteresis/cooldown to prevent mode oscillation.

## Risks and non-goals

- Do not treat virtual RAM as physical memory.
- Do not assume Snapdragon family membership guarantees QNN/HTP compatibility.
- Do not infer performant compute from Vulkan version alone.
- Do not assume Android processes run indefinitely in background.
- Do not hard-depend on ExecuTorch, QNN or one vendor runtime in the portable core.
- Do not make phone serving a dependency for desktop/server inference.
- Do not optimize only for burst benchmarks; thermal steady state is mandatory.
- Do not implement distributed inference before single-device correctness, security and telemetry.

## P6 acceptance gate

P6 succeeds only when:
1. AArch64 Linux CPU inference builds and passes reference correctness tests.
2. Runtime dispatch selects only supported ARM kernels and reports its choice.
3. At least one Q4/Q8 format has verified packing/dequant/kernel parity on ARM.
4. Android arm64-v8a CPU inference runs on the target with reproducible model/context/physical-memory limits.
5. Vulkan or QNN paths pass device/operator conformance and beat CPU on a thermally stabilized workload.
6. Service requires explicit user enablement, authentication, bounded queues and safe shutdown.
7. Sustained thermal, battery/power, memory and network measurements are recorded.
8. Support claims identify exact handset, Android build, SoC, backend, driver/runtime, model and quantization.

## Primary references

- Qualcomm, [Snapdragon 6 Gen 3](https://www.qualcomm.com/smartphones/products/6-series/snapdragon-6-gen-3-mobile-platform) — CPU/GPU/Hexagon and graphics APIs.
- PyTorch, [ExecuTorch on Android](https://docs.pytorch.org/executorch/stable/using-executorch-android.html) — arm64-v8a and Android integration.
- PyTorch, [Android backends](https://docs.pytorch.org/executorch/stable/android-backends.html).
- PyTorch, [Qualcomm AI Engine backend](https://docs.pytorch.org/executorch/stable/backends-qualcomm.html) — QNN and chipset constraints.
- Android Developers, [Background execution limits](https://developer.android.com/about/versions/oreo/background.html).
- Android Developers, [Background optimization](https://developer.android.com/topic/performance/background-optimization).
- Android Developers, [Doze and App Standby](https://developer.android.com/training/monitoring-device-state/doze-standby).

Research reviewed 2026-12-04. Recheck vendor support matrices and SDK versions when P6.1 begins.
