# P3.13b — Bounded expert device residency and promotion

**Date:** 2026-12-08 UTC  
**Status:** bounded reusable primitive validated; P3.13b complete, P3.13c remains open.

Added `shared/expert_device_promotion.{h,c}`. It owns bounded opaque device allocations, enforces slot/byte capacity, copies from a P3.13a host lease, requires a completion fence before publishing the GPU residency move, and retains the host allocation as a rollback replica. Successful device acquisitions return unique residency lease tokens and opaque device addresses; active leases block eviction. Eviction first transitions residency to EVICTING, releases the retained host replica and device allocation, then commits the cold state. A failed allocation, copy, or synchronization cleans the partial target while preserving the host copy and host residency.

The fake backend test injects each of those three failures and confirms the host remains readable, registry state remains READY/HOST_RAM, device capacity returns to zero, and retries can succeed. It also checks exact promoted bytes, copied lease rejection, lease-protected eviction, six concurrent acquire/release callers, device capacity telemetry, cleanup, no-AVX, ASan/UBSan, ThreadSanitizer and 100 repeated runs.

The actual Driver API backend passed a bounded 4 KiB promotion and D2H exact-byte comparison on T5500 physical GPU1, UUID `GPU-027a17b6-6c89-5218-6011-b90f4980362d`, under the nonblocking exclusive lock `/home/mkinney/LLM/.gpu.lock`. The binary filters visibility to that exact UUID and asserts the reported UUID. GPU1 returned to 0 MiB/0% after cleanup. GPU0 remained at 14,855 MiB with hosted-service PID 1164 unchanged and was not visible to the test. No timing or throughput was collected.

See [validation transcript](evidence/2026-12-08-p3-13b-device-promotion/validation.txt), [manifest](evidence/2026-12-08-p3-13b-device-promotion/manifest.json), [API](../../shared/expert_device_promotion.h), [implementation](../../shared/expert_device_promotion.c), [fake backend test](../../01-qwen3-inference/test_expert_device_promotion.c), and [bounded CUDA test](../../01-qwen3-inference/test_expert_host_promotion_cuda.c).

The backend synchronization contract requires a failed fence to guarantee no outstanding operation can still touch the destination; release is infallible. This module is not integrated into a model runtime, does not schedule experts, and provides no inference, quality, or performance claim. P3.13c remains blocked on a real model route.
