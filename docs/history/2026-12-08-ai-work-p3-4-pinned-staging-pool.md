# AI-assisted work record — P3.4 bounded pinned staging pool

- **Date:** 2026-12-08 UTC
- **Task IDs:** P3.4, including P3.4a and P3.4b.
- **Start commit:** `9050585`
- **Scope:** implement a bounded reusable host staging pool and validate a small real CUDA registration/copy/unregister path on authorized T5500 GPU1.
- **Repository skills applied:** `task-execution`, `docs-maintenance`, `hardware-inventory`, `benchmarking`, `api-and-interface-design` (files read from `.agents/skills/`).
- **Research:** NVIDIA CUDA Driver API `cuMemHostRegister` docs and CUDA Programming Guide page-locked/mapped host memory section. NVIDIA warns excess pinning reduces memory available for paging; refs appear in the P3.4 planning note.
- **Implementation:** `shared/pinned_staging_pool.{h,c}`, deterministic fake-backend tests, test-only dynamically loaded CUDA Driver API backend and `gpu-pinned-staging-test` target fixed to the T5500 GPU1 UUID.
- **Validation:** backend fake covers aligned sizing, byte/slot caps, reuse, peak telemetry, stale leases, active-lease refusal, registration-failure cleanup and unregister retry. On T5500 GPU1, a 4 KiB host page was registered, 512 bytes copied H2D/D2H with exact parity, and unregistered. GPU1 ended at 0 MiB / 0% and 42 C; GPU0 was hidden from the process. ASan/UBSan and P3.1–P3.3 regression checks pass.
- **Hardware impact:** bounded single-GPU1 operation under exclusive `/home/mkinney/LLM/.gpu.lock`; no kernel, benchmark, sustained load or GPU0 access.
- **Boundary:** the CUDA backend remains a test-only adapter; runtime integration, direct mapped-host kernel access, large staging windows and scheduling are not claimed. P0.7 still blocks sustained and dual-GPU work.
- **Evidence:** [P3.4 transcript](evidence/2026-12-08-p3-4-pinned-staging-pool/validation.txt) and [machine-readable manifest](evidence/2026-12-08-p3-4-pinned-staging-pool/manifest.json).
- **End commit:** recorded after commit.
