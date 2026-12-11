# P1.442 — Close the layer-4 benchmark allocation lifecycle

**Measured:** 2026-12-09 06:04–06:08 UTC on T5500 (`192.168.0.203`). The ASan/UBSan run exposed a process-exit retention of 98,804,280 bytes across 82 allocations in the benchmark harness. The harness now frees route scratch buffers, each expert's IQ2_XXS/IQ4_NL payloads, and the loaded bundle arrays after the worker pool has shut down.

## Validation

The updated source compiled with GCC warnings as errors, baseline x86-64 flags, and AddressSanitizer plus UndefinedBehaviorSanitizer. On the pinned P1.437 bundle, persistent-pool runs at 2, 3, 6 and 12 workers each used five warmups and nine measured iterations. All 36 measured outputs passed the `1e-3` capture gate; maximum SiTU error was `1.43051147e-6`. LeakSanitizer and UBSan emitted no diagnostics, and all four processes exited successfully. GPU1 stayed at 0 MiB / 0%; GPU0's preexisting hosted server remained unchanged at 14,889 MiB / 0% sampled utilization.

A ThreadSanitizer build was attempted but its runtime exited before the benchmark with `FATAL: ThreadSanitizer: unexpected memory mapping ...`. This host limitation gives no race verdict. ASan/UBSan do not replace a race detector.

## Scope

This closes normal-exit resource release for the benchmark harness and verifies its repeated persistent-pool lifecycle under ASan/UBSan. It does not claim full Inkling inference, GPU execution, production scheduling, or race freedom.

## Evidence

- [Sanitizer logs, source/binary hashes and host state](evidence/2026-12-09-p1-442-benchmark-lifecycle/)
- [P1.442 evidence verifier](../../scripts/test_p1_442_benchmark_lifecycle_evidence.py)
