# P1.140 Inkling CPU runtime boundary design

- **Date:** 2026-12-05
- **Result:** accepted design; no runtime implementation or support claim.
- **Decision:** isolate Inkling's GGUF contract, tensor views, graph/state and CPU operators from the existing Qwen3 `.asmbin` loader/forward path.
- **Acceptance:** staged gates cover fail-closed metadata, 48-visit/isolated-state mapping, tensor oracles, source-ordered operator comparisons, base top-logit parity, separate adapter parity, quality, and per-target CPU benchmarks.
- **Constraints:** no speculative kernels, GPU/Volta stress or hybrid scheduler work before their prerequisites. T5500 remote and GPU safety/occupancy blockers remain unchanged.
- **Next:** P1.141 — standalone metadata-only Inkling contract validator with mutation rejection; no payload conversion or inference.

See the [runtime boundary plan](../planning/2026-12-05-inkling-cpu-runtime-boundary.md) and [decision D-012](../planning/decision-log.md#d-012--isolate-inkling-cpu-execution-from-the-qwen3-runtime).
