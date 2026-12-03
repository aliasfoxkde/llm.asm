# Features and support matrix

This document is the user-facing capability index. Detailed implementation, commands and acceptance evidence remain in their linked references. Status describes documented evidence, not aspiration.

## Status definitions

- **Supported:** implemented and exercised by the documented tests on a specified target.
- **Experimental:** implemented but limited, opt-in, or not yet validated across all relevant workloads.
- **Planned:** design exists; implementation is not complete.
- **Blocked:** progress depends on an unresolved compatibility, hardware, model or external constraint.
- **Not supported:** explicitly outside the current implementation.

## Current repository capabilities

| Capability | Status | Scope / detail |
|---|---|---|
| Linux x86-64 CPU inference | Supported, target-dependent | Existing CPU executable; exact ISA requirements must be checked against [target matrix](research/2026-12-03-heterogeneous-memory-residency.md#2-target-hardware-matrix) |
| NVIDIA PTX GPU inference | Supported on documented targets | Current PTX guide specifies compute capability 8.0+; see [GPU guide](../01-qwen3-inference/GPU.md) |
| Q8_0 model weights | Supported for documented formats | See exporters and [GPU guide](../01-qwen3-inference/GPU.md) |
| Dedicated ternary / 2-bit path | Supported for documented ternary models | See [GPU guide](../01-qwen3-inference/GPU.md) |
| FP32 / FP16 / INT8 KV variants | Supported for documented builds | Per-build accuracy/performance characteristics in [GPU guide](../01-qwen3-inference/GPU.md) |
| OpenAI-compatible server | Supported for documented endpoints | See [GPU guide](../01-qwen3-inference/GPU.md) |
| KV snapshots | Supported for documented CPU/GPU configurations | See [GPU guide](../01-qwen3-inference/GPU.md) |
| General CPU Q4_0 / Q4_K | Planned | Phase P1; validate upstream format/kernel port before support claims |
| General GPU Q4 weights | Planned / unverified | Phase P2; existing guide does not document general Q4 GPU weights |
| Intel i5-13600K runtime tuning | Planned | AVX2 and P/E core-aware validation required |
| Xeon X5675 CPU inference | Blocked pending ISA validation | Require a safe baseline / SSE4.2-compatible execution path; do not assume AVX2 |
| RTX 5060 Ti 16GB | Planned target validation | CC 12.0; reproduce current documented backend and establish fresh baselines |
| Tesla V100 16GB | Blocked pending Volta backend | CC 7.0, below current documented CC 8.0 minimum |
| Dual-V100 execution | Planned / physically gated | Verify T5500 power, cooling, PCIe links, card SKU and peer access first |
| Shared host-resident PLE/Engram table | Planned | One canonical host backing, bounded mappings/staging, per-GPU cache |
| GPU-resident expert scheduled by CPU | Architecture supported in principle; implementation planned | GPU executes its local resident weights; CPU dispatch does not imply CPU can compute against VRAM |
| CPU/GPU concurrent expert execution | Planned, opt-in | Must beat best single-backend baseline at matched quality |
| First-run hardware/model autotuning | Planned | Phase P4 |
| Configuration UI and optimization dashboard | Planned | Phase P5 |

## User-facing capability rule

Never advertise a row as supported more broadly than its acceptance evidence. Include exact CPU ISA, GPU compute capability, driver, model format, quantization, and workload scope when relevant. A capability proven on the RTX 5060 Ti does not imply V100 support, and vice versa.

## Where to find detail

- Implementation status: [TASKS.md](TASKS.md)
- Design and rationale: [planning/](planning/README.md)
- Research and external references: [research/](research/README.md)
- Current measured baselines: [knowledge/baselines.md](knowledge/baselines.md)
- Runtime and model constraints: [knowledge/glossary.md](knowledge/glossary.md)
