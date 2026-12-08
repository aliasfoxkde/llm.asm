# P3.13b.1 — Bounded V100 host-to-device expert promotion smoke

**Date:** 2026-12-08 UTC  
**Status:** bounded test-only smoke passed; P3.13b remains open.

Added `test_expert_host_promotion_cuda.c` and a Make target that takes the repository GPU lock exclusively and filters CUDA visibility to the configured V100 GPU1 UUID. The program independently reads the CUDA Driver API UUID and fails closed unless it matches `GPU-027a17b6-6c89-5218-6011-b90f4980362d`. It stages 4 KiB of deterministic bytes through P3.13a, acquires a host lease, performs a synchronous H2D copy and context fence, copies back, and checks exact byte parity. It then exercises host→GPU metadata movement and restores host metadata for test cleanup.

The test passed on T5500 through `192.168.0.203`, using `/home/mkinney/LLM/.gpu.lock` nonblocking exclusive. GPU1 returned to 0 MiB after the run. GPU0 remained at 14,855 MiB used and its existing hosted-service process (PID 1164, 14,852 MiB) was unchanged; GPU0 was never visible to the test. GPU1 was 0% utilization/25.92 W before and after; no timing or throughput measurement was collected.

Validation details and hashes are in [the evidence manifest](evidence/2026-12-08-p3-13b-v100-promotion-smoke/manifest.json) and [transcript](evidence/2026-12-08-p3-13b-v100-promotion-smoke/validation.txt).

This verifies a bounded transfer and metadata transition, not a reusable device-residency manager. P3.13b.2 remains open for persistent device allocation ownership, device leases/eviction, and injected allocation/copy/fence failure rollback that preserves the host source. P3.13c remains blocked on an actual model runtime route. No sustained load or GPU0 activity occurred.
