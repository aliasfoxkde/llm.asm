# Mapped-host row-read benchmark: interpretation and follow-up

**Date:** 2026-12-08 UTC
**Status:** exploratory measurement; not a placement-policy decision.

## Question

For a small lookup workload on the T5500 V100, how does a kernel reading selected rows directly from a mapped host file compare with CPU gathering those rows into pinned memory and synchronously copying them to the GPU?

## Observation

The bounded test used an 8 MiB synthetic read-only table and 8,192 queries of 256-byte rows for each of three patterns. In one session, direct mapped reads measured 306.516 µs for hot 64 KiB, 353.577 µs for sequential 2 MiB, and 353.671 µs for deterministic random 8 MiB. Gather plus synchronous H2D measured 728.311, 764.060, and 911.477 µs. Exact checksum parity passed for all rows. The raw per-sample record, device state, exact GPU UUID, source/binary hashes and timing boundaries are in the [P3.6a report and evidence](../history/2026-12-08-p3-6a-v100-mapped-read-benchmark.md).

## Interpretation

This experiment establishes a test path, not a general result about host mapping. The measurement is synthetic, samples a single V100 session, and runs while the CPU evaluation pilot shares physical cores with the benchmark process. The comparison includes CPU gather time and synchronous H2D, so host contention particularly affects the staged path. Direct timing includes a launch and synchronization; the logical byte rate counts the 256-byte row payload and does not represent PCIe wire traffic.

The direct kernel uses one warp per row with adjacent lanes reading adjacent 32-bit words, and a warp XOR reduction. This gives coalesced accesses within each row; it does not test Qwen4 PLE hashing, BF16 consumption, repeated expert reuse, batching decisions, or actual inference. The 8 MiB file is synthetic and the test does not prove table-scale behavior for the 40.96 GB model table.

Therefore, do not choose direct mapping as the production policy from these results. The next discriminating evidence is a quiet-host repeat with raw samples plus a query trace captured from the intended model path. The RTX lane remains gated by P0.10. Caching and asynchronous staging need separate comparisons with transfer overlap, cache hit/miss behavior and end-to-end output parity.

## Source references

- NVIDIA [CUDA Driver API memory management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html) documents host registration, device pointer lookup and unregister lifecycle.
- NVIDIA [CUDA Programming Guide: page-locked and mapped memory](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/understanding-memory.html) describes mapped host access and the host/device interconnect trade-off.
- NVIDIA [CUDA Driver API types and flags](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html) documents the device capabilities and read-only registration flag used by this route.
- [Phase 3 checklist](../tasks/phase-3-shared-memory-expert-residency.md) owns task acceptance and P3.6b status.
