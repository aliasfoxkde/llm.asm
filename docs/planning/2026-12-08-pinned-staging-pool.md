# P3.4 — Bounded staging pool contract

**Status:** bounded host pool and a test-only CUDA Driver API backend passed a one-page T5500 GPU1 registration/copy/unregister validation. Runtime integration and broader device mapping remain open.

## Contract

The pool allocates aligned chunks only on demand, registers each chunk through a supplied backend, and reuses released chunks. It bounds both total registered capacity and slot count, records current and peak registered bytes, and uses generation-tagged leases to reject stale releases. All pool operations are externally serialized. A failed registration frees the candidate allocation. Unregistration failure preserves registered state so cleanup can be retried. Destroy refuses active leases and can be retried after backend cleanup failure.

The pool implementation deliberately has no CUDA link dependency. Backend callbacks provide allocation, host registration, unregister and deallocation. Deterministic fake-backend tests cover reuse, limits, stale leases and failure cleanup. A separate test-only backend dynamically loads CUDA Driver API registration symbols, selects the V100 context through the UUID-filtered visible device, registers one 4 KiB page, performs 512-byte H2D/D2H copy parity, and unregisters before context teardown. This validates the backend contract on that device, but does not add the callback implementation to the inference runtime.

## CUDA constraints from NVIDIA documentation

NVIDIA describes `cuMemHostRegister` as page-locking and mapping the specified range. It warns that excessive pinned memory reduces memory available to paging and recommends sparing use for staging areas. CUDA page-locked memory can support asynchronous copies; direct mapped access still traverses the CPU–GPU interconnect and does not match local VRAM behavior. Therefore, the pool stays byte bounded and is intended for reusable transfer staging, not pinning the 40.96 GB PLE table.

## Gate

P3.4's allocator acceptance is complete for a reusable host component: fake-backend tests prove pool limits/reuse/failures, and the test-only CUDA backend proves bounded V100 registration, copy parity and unregister. The production inference path does not yet use the pool. The GPU test ran only under the existing authorized bounded single-GPU1 allowance, with the exclusive lock and exact UUID; it was not a stress test. P0.7 still blocks sustained and multi-GPU testing. Direct mapped-host kernel access and per-device mapping are P3.5, not validated by this staging copy.

## References

- NVIDIA [CUDA Driver API memory management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html) — `cuMemHostRegister`/unregister semantics and registration flags.
- NVIDIA [CUDA Programming Guide: unified and system memory](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/understanding-memory.html) — page-locked host-memory use and mapped-host access costs.
- [P0.7 T5500 GPU physical/safety gate](../tasks/phase-0-source-hardware-model-baseline.md#p07-validate-t5500-physical-gpu-safety) — bounded GPU1 authorization and unresolved expansion gate.
- [P3.4 task checklist](../tasks/phase-3-shared-memory-expert-residency.md#checklist) — acceptance scope and telemetry requirements.
