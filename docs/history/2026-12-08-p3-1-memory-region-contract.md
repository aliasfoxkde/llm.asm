# P3.1 — Memory-region contract prototype

**Date:** 2026-12-08  
**Status:** contract and lifecycle tests pass; no runtime memory backend is claimed.

Added `shared/memory_region.{h,c}` as a non-owning metadata/state model. It records backing type and address/size, logical and device owner, alignment, mutability, host pin state, generation, per-device mapping addresses and lengths, in-flight references, lifecycle state, and typed errors. The caller owns all backing/mapping allocations and serializes operations externally. Finalization requires `RETIRING`, zero references, and no device mappings; actual freeing remains with the owner.

`make test-memory-region` passed lifecycle, two-device mapping, capacity, alignment/range, ownership, pin-state, in-flight mutation, retirement/finalization, and released-state checks. `scripts/audit_isa.py --no-avx` found no VEX/AVX instructions. A separate AddressSanitizer/UndefinedBehaviorSanitizer build passed. `make docs-check` and `git diff --check` passed.

This contract module does not allocate memory, register host pages, create CUDA mappings, perform transfers, provide thread synchronization, or integrate with model loading. P3.2 onward remains todo and requires actual table artifacts, supported-device parity, and measured transfer behavior.

See the [P3.1 contract design](../planning/2026-12-08-memory-region-contract.md), [header](../../shared/memory_region.h), [implementation](../../shared/memory_region.c), and [test](../../01-qwen3-inference/test_memory_region.c).
