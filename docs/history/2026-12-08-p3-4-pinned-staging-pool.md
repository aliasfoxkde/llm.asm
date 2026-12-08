# P3.4 — Bounded pinned staging pool

**Date:** 2026-12-08 UTC
**Status:** complete as a reusable bounded pool and bounded V100 backend validation; test backend is not integrated into inference.

Implemented an aligned, reusable staging pool with a supplied allocation/registration backend, maximum slot and registered-byte limits, generation-tagged leases, current/peak registered-byte accounting and retryable cleanup. The no-CUDA fake backend exercises reuse, capacity checks, stale leases, registration cleanup, in-flight destroy refusal and unregister retry.

A test-only CUDA Driver API adapter dynamically loads the installed driver, requires the exact T5500 GPU1 UUID in `CUDA_VISIBLE_DEVICES`, verifies the visible device is V100 CC7.0, creates its context, registers one 4 KiB host page, performs a 512-byte H2D/D2H copy parity check and unregisters the page before context teardown. The command held the exclusive shared GPU lock. GPU0 was not visible. GPU1 returned to 0 MiB / 0% at 42 C after the test. This validates a tiny staging transfer, not mapped-host kernel reads, throughput, runtime integration or safety for sustained/dual-GPU work.

## Validation

- `make test-pinned-staging-pool`: passed; baseline x86-64 no-AVX audit passed.
- `make build/test_pinned_staging_cuda` and no-AVX audit: passed.
- ASan + UBSan fake-backend test: passed.
- `make test-qwen4-ple test-readonly-file-region test-memory-region docs-check`: passed.
- T5500 exact-UUID test: 4,096 registered bytes peak, 512 bytes copied, parity passed, unregister/cleanup passed.
- No performance benchmark or sustained GPU load was run.

See [pool design](../planning/2026-12-08-pinned-staging-pool.md) and [validation evidence](evidence/2026-12-08-p3-4-pinned-staging-pool/validation.txt).
