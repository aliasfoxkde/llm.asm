# P3.7 — Asynchronous gather and staging pipeline

**Status:** test-only two-slot V100 pipeline validated; production runtime integration remains open.

## Contract

CPU gather writes each query batch into a registered pinned lease. An asynchronous H2D copy and its consuming kernel are submitted to the same non-blocking CUDA stream. The producer keeps the lease active until a completion event recorded after the kernel has completed. Only then may the checksum/output be read and the lease returned to the pool. If either stream submission fails after an H2D request, cleanup synchronizes the context before releasing pinned memory.

The test prototype uses a fixed two-slot queue, a 2 MiB pinned-byte cap, 1 MiB batch payloads and four total batches. It prepares the next free slot without waiting for the earlier stream, then waits on the matching event before slot reuse. The bounded GPU check proves ordering, lease lifetime, output parity and cleanup. It does not establish that the hardware overlapped H2D and compute, quantify overlap, or improve any model workload.

## Runtime requirements before production use

- Replace fixed test buffers with queue configuration whose maximum pinned bytes and in-flight batches are explicit and validated.
- Make queue ownership and cancellation semantics explicit. A request may release a lease only after its fence completes or after a safe device-wide recovery path.
- Keep every transfer and consumer operation ordered on a documented stream/fence; do not reuse a host slot based on submission return alone.
- Add deterministic fake-backend coverage for queue full, transfer failure, kernel failure, cancellation, stale completion and cleanup retry.
- Integrate with the model path only after row-source identity, Qwen4 PLE metadata/format handling and CPU result parity are connected. The current test has no parser or inference call site.
- Measure pinned-byte peaks, queued batch count, CPU gather time, transfer time, fence wait and end-to-end latency separately. Establish a quiet-host reference and repeat with model-derived query traces before policy selection.

## Hardware limits and references

The test is UUID-filtered to T5500 GPU1 and guarded by `/home/mkinney/LLM/.gpu.lock`. RTX validation remains under P0.10. P0.7 continues to block sustained and multi-GPU load.

- NVIDIA [CUDA Driver API asynchronous data transfer](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html) — host-to-device async transfer contract.
- NVIDIA [CUDA Driver API stream management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html) and [event management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EVENT.html) — stream/event ordering and completion APIs.
- [P3.4 bounded staging pool](2026-12-08-pinned-staging-pool.md) — registered-memory ownership and pool limits.
- [P3.7 task acceptance](../tasks/phase-3-shared-memory-expert-residency.md#checklist).
