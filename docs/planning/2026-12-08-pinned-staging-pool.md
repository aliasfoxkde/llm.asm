# P3.4a — Bounded staging pool contract

**Status:** generic host-side allocator and injectable registration lifecycle implemented; CUDA Driver API backend and live device registration remain unvalidated.

## Contract

The pool allocates aligned chunks only on demand, registers each chunk through a supplied backend, and reuses released chunks. It bounds both total registered capacity and slot count, records current and peak registered bytes, and uses generation-tagged leases to reject stale releases. All pool operations are externally serialized. A failed registration frees the candidate allocation. Unregistration failure preserves registered state so cleanup can be retried. Destroy refuses active leases and can be retried after backend cleanup failure.

The implementation deliberately has no CUDA link dependency. Backend callbacks provide allocation, host registration, unregister and deallocation. The deterministic test uses fake callbacks and does not pin pages or prove CUDA behavior. A real backend must bind to the repository's selected CUDA Driver API route, select the intended device/context, and implement the correct host registration flags. It must also handle the driver rule that registration can map pages for selected devices and may require per-device mapping/alias handling.

## CUDA constraints from NVIDIA documentation

NVIDIA describes `cuMemHostRegister` as page-locking and mapping the specified range. It warns that excessive pinned memory reduces memory available to paging and recommends sparing use for staging areas. CUDA page-locked memory can support asynchronous copies; direct mapped access still traverses the CPU–GPU interconnect and does not match local VRAM behavior. Therefore, the pool stays byte bounded and is intended for reusable transfer staging, not pinning the 40.96 GB PLE table.

## Gate

P3.4a is complete only as the backend-neutral pool and fake-backend lifecycle. P3.4 is not complete until a real CUDA backend is validated on the authorized V100 GPU1 route with a very small bounded allocation, registration/copy parity, synchronization, unregister and failure cleanup. This remains subject to P0.7's physical/power evidence conditions and the repository's GPU lock/UUID rules. No GPU action was part of P3.4a.

## References

- NVIDIA [CUDA Driver API memory management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html) — `cuMemHostRegister`/unregister semantics and registration flags.
- NVIDIA [CUDA Programming Guide: unified and system memory](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/understanding-memory.html) — page-locked host-memory use and mapped-host access costs.
- [P0.7 T5500 GPU physical/safety gate](../tasks/phase-0-source-hardware-model-baseline.md#p07-validate-t5500-physical-gpu-safety) — bounded GPU1 authorization and unresolved expansion gate.
- [P3.4 task checklist](../tasks/phase-3-shared-memory-expert-residency.md#checklist) — acceptance scope and telemetry requirements.
