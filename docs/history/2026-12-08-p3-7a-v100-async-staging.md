# P3.7a — Bounded V100 asynchronous staging pipeline

**Date:** 2026-12-08 UTC
**Status:** test-only queue lifetime and parity passed on T5500 GPU1; P3.7 runtime integration remains open.

Extended the dynamic CUDA Driver API test with a two-slot bounded staging pipeline. For each slot, CPU gather fills a registered lease, `cuMemcpyHtoDAsync` and the consumer checksum kernel are enqueued on a non-blocking stream, and an event is recorded after the kernel. The host keeps the lease active until that event is synchronized and both the copied row bytes and per-row XOR outputs are checked. Two slots allow the host to gather and submit a second batch before waiting for the first slot; the test drains and reuses slots only after their matching fences complete.

On the T5500 V100, four 1 MiB batches traversed this pipeline: two slots, four completion events, 4 MiB of H2D input, and a measured 2 MiB peak pinned pool. The returned GPU row bytes matched the active pinned lease exactly and every row checksum matched the CPU source. The test completed under the exclusive GPU lock with only the GPU1 UUID visible; GPU0 was hidden. GPU1 returned to 0 MiB, 4% utilization, 45.45 W and 42 °C (configured limit 150 W).

This proves the test path's transfer ordering, explicit completion fences, bounded leases and parity. It does not measure actual H2D/compute overlap, runtime performance, a model-derived table path or an end-to-end inference improvement. The active CPU pilot remains on the T5500, so no throughput conclusion is made. P3.7b remains open for inference integration, failure/backpressure handling and a quiet-host workload evaluation.

See the [P3.7 pipeline design](../planning/2026-12-08-async-staging-pipeline.md), [Phase 3 checklist](../tasks/phase-3-shared-memory-expert-residency.md), and [raw evidence](evidence/2026-12-08-p3-7a-v100-async-staging/).
