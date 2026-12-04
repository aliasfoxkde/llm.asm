# Phase 6 — ARM64, Android and low-power mobile/edge inference

**Status:** todo — future/stretch phase  
**Priority:** downstream of P0–P5; not on current critical path  
**Research:** [ARM64 and Android feasibility](../research/2026-12-04-arm64-android-mobile.md)  
**Decision:** [D-010](../planning/decision-log.md#d-010--keep-armmobile-as-a-portable-downstream-backend-workstream)

## Goal

Add a portable ARM64 execution tier and investigate Android deployment without destabilizing x86/NVIDIA. Long-range stretch: a phone running small local models as a low-power, authenticated inference node on a trusted LAN.

P6 starts with feasibility and architecture boundaries. It does not assume the target Snapdragon 6 Gen 3 handset supports QNN/Hexagon, Adreno acceleration or indefinite Android background execution.

## Entry conditions

- P0 source, hardware, model and baseline inventory accepted.
- P1/P2 CPU/GPU execution contracts stable enough to define backend interfaces.
- P3 memory ownership/residency semantics documented.
- P4 benchmark manifests record hardware, model, quality, memory, energy and thermals.
- P5 configuration can express device policies and explicit backend selection.
- User explicitly approves P6 or the core roadmap is complete and P6 is selected next.

Research and interface reviews may happen earlier. Implementation remains deferred until entry review passes.

## Atomic checklist

All tasks begin todo. Do not check a task without linked evidence.

| ID | Status | Atomic task | Acceptance / artifact |
|---|---|---|---|
| P6.1 | todo | Inventory AArch64 Linux and exact Android target: CPU cores, HWCAP/HWCAP2, RAM, storage, Vulkan, NDK and OEM build | Machine-readable manifest; assumptions separated from observations |
| P6.2 | todo | Define architecture-neutral backend, tensor, memory and capability interfaces | Interface proposal and compatibility tests; existing backends unchanged |
| P6.3 | todo | Define/verify portable scalar reference path for required operators | Reference outputs and tests serve as ARM kernel oracle |
| P6.4 | todo | Establish AArch64 Linux build and baseline inference | Reproducible build/run on real ARM64 hardware or documented blocker |
| P6.5 | todo | Implement NEON kernels for measured bottlenecks | Kernel parity, tail/alignment tests and repeatable benchmark |
| P6.6 | todo | Add runtime HWCAP dispatch and optional dot-product/I8MM tiers | Diagnostics report selected tier; unsupported instructions never execute |
| P6.7 | todo | Port and validate selected Q4/Q8 formats on AArch64 | Independent packing/dequant parity and model quality report |
| P6.8 | todo | Add Android NDK arm64-v8a CPU build and device bring-up | Install/run using documented adb workflow; no root |
| P6.9 | todo | Measure Android model load, context/KV budget, memory pressure and sustained CPU throughput | Reproducible phone baseline with physical RAM accounting |
| P6.10 | todo | Probe Adreno Vulkan and implement minimal compute prototype only if viable | Device manifest, conformance suite and thermally stabilized CPU comparison |
| P6.11 | todo | Verify exact SM6475 QNN/Hexagon support, SDK and operator/model coverage | Supported/unsupported finding with exact SDK/chipset evidence |
| P6.12 | todo | Design Android service lifecycle, foreground notification, authentication, queue limits and safe shutdown | Threat model and lifecycle test plan; opt-in service |
| P6.13 | todo | Implement authenticated LAN OpenAI-compatible endpoint and thermal/power policies | End-to-end client test, bounded concurrency, safe stop and telemetry |
| P6.14 | todo | Evaluate phone as edge node and optional multi-node participant | Tokens/joule, sustained throughput, latency, network cost and go/no-go report |

## Sequencing

1. P6.1 feasibility/device manifest.
2. P6.2–P6.3 interfaces and reference tests.
3. P6.4–P6.7 Linux AArch64 CPU and quantization.
4. P6.8–P6.9 Android CPU bring-up and device baseline.
5. P6.10 and P6.11 independent Vulkan/QNN feasibility tracks; stop if SDK/operator support is not viable.
6. P6.12–P6.13 service lifecycle and LAN API after local inference is reliable.
7. P6.14 edge-node evaluation after single-device service gates pass.

## Non-goals

- No requirement to port every x86 assembly kernel to ARM.
- No requirement to use a vendor NPU or proprietary SDK.
- No requirement to embed ExecuTorch; it is a reference/integration option, not the engine architecture.
- No claim that a phone replaces workstation or T5500.
- No distributed inference before single-device correctness, security and telemetry.
- No root requirement for normal Android deployment.

## Performance, quality and security gates

Compare the phone against its own CPU baseline at matched model/quality settings. Record warm-up, repeated runs, thermally stabilized behavior, model/context, physical RAM, battery/plugged-in state, network, latency, tokens/sec, useful tokens/joule and output quality. Reject gains that disappear after thermal stabilization or rely on swap as RAM.

Require explicit user opt-in, visible service state, LAN-only binding by default, per-client authentication/revocation, TLS on untrusted networks, queue/rate limits, cancellation, safe model unload and shutdown, thermal/battery hysteresis and documented Doze/OEM behavior.

## Completion

P6 is complete only when every supported ARM/Android claim has exact device/runtime/model evidence, or unsupported accelerator paths are explicitly closed with rationale. Phone-server stretch may be dropped independently if sustained performance, thermals, lifecycle or security fail acceptance.
