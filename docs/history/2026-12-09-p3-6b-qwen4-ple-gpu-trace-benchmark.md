# P3.6b.3 — Qwen4 PLE prompt-trace mapped-read benchmark

**Captured:** 2026-12-09, T5500 at `192.168.0.203`  
**Result:** three bounded GPU1 runs passed exact row-checksum parity for the complete 512-access Qwen4 prompt-prefill PLE trace. This closes the T5500 trace-comparison subtask only.

## Source and setup

The benchmark consumed the 512 row indices produced by [P3.6b.2](2026-12-09-p3-6b-qwen4-ple-prompt-trace.md) from the pinned upstream Qwen4 tokenizer output. The trace has 488 distinct rows, 519 actual 4 KiB file pages, and 131,072 requested row bytes. GGUF tensor data starts at byte 192; 31 distinct rows cross a page boundary. The source PLE shard is 40,960,917,696 bytes with SHA-256 `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49` from the pinned artifact manifest. The benchmark mapped and registered only the 519 selected pages (2,125,824 bytes), not the whole shard.

The test-only C harness opens independent read-only 4 KiB file-page mappings, registers only those selected pages for device mapping, and runs an `sm_70` PTX warp-per-row XOR checksum kernel. The comparison path copies the same rows into a bounded registered buffer, performs synchronous H2D, and runs the same kernel. Both paths passed exact CPU checksum parity. Nine warmed samples were measured per path per process; the report uses the median of three process medians. Page mapping, source-page prefault and GPU registration setup are reported separately from timed kernel/copy work.

The run used Tesla V100-SXM2 GPU1, UUID `GPU-027a17b6-6c89-5218-6011-b90f4980362d`, PCI `0000:04:00.0`, compute capability 7.0, driver 580.196.07 and a configured 150 W limit. The shared GPU lock was held and `CUDA_VISIBLE_DEVICES` exposed only GPU1. GPU0's hosted service remained untouched at 14,889 MiB; GPU1 returned to 0 MiB and the lock was free after the runs. The new Makefile target was also built and run on T5500 from an isolated temporary source directory using its GCC 13.3 toolchain; it exited 0 and passed parity. That extra smoke is retained separately and excluded from the table.

## Results

| Process | Direct mapped kernel median | Gather + H2D + same kernel median | Source-page registration setup |
|---|---:|---:|---:|
| 1 | 36.452 µs | 131.942 µs | 71.120 ms |
| 2 | 36.477 µs | 131.471 µs | 70.760 ms |
| 3 | 36.856 µs | 131.078 µs | 69.705 ms |
| **Median** | **36.477 µs** | **131.471 µs** | **70.760 ms** |

The timed direct kernel was 3.60× faster than gather plus H2D for this one trace batch, saving about 95.0 µs per batch. Setup medians were 11.6 µs to open/stat the file, 1.473 ms to map selected pages, 0.138 ms to read/prefault trace rows, and 70.760 ms to register selected source pages and obtain device aliases. The staging buffer registration median was 0.242 ms. These setup costs are not included in the kernel/copy medians.

Across the three repeated runs, 100 ms telemetry sampled GPU1 at up to 311 MiB, 7% utilization, 45.00 W and 43°C. Before and after snapshots showed GPU1 at 0 MiB; GPU0 remained at 14,889 MiB and 0%. Each process exited 0 and reported `parity=PASS`. Raw logs, snapshots and telemetry are in the [evidence directory](evidence/2026-12-09-p3-6b-qwen4-ple-gpu/).

## Interpretation and limits

The direct path's measured operation is faster, but its per-trace page-registration cost is roughly 70.5 ms higher than staging-buffer registration. At the observed 95 µs saving per batch, that setup only pays back after hundreds of reuses of an equivalent registered page set. This single prompt therefore does not justify a direct-mapping policy; repeated prompts usually select different rows, and a persistent cache would need its own bounded-lifetime and eviction measurements.

This is a CUDA memory-path microbenchmark using a checksum kernel, not Qwen4 inference, PLE BF16/hash computation, a llama.cpp or `llm.asm` runtime callback, generated-token trace, or end-to-end latency measurement. It covers one tokenizer-derived prompt and one V100. RTX mapping remains gated by P0.10, and this bounded run does not resolve the separate P0.7 physical power-path qualification. See the machine-readable [manifest](evidence/2026-12-09-p3-6b-qwen4-ple-gpu/manifest.json) and preserve the parent P3.6b as partial.

## Implementation corrections found during validation

An initial run registered individual pages inside one 40.96 GB virtual mapping and did not complete within the 90-second bound. The harness was changed to map each selected file page separately; the bounded registration phase then completed in about 70 ms. A 32-row CUDA smoke test also caught a PTX index error that double-counted word 32 and read past the row. The kernel was corrected to load exactly `lane` and `lane + 32`; the smoke and all three full-trace runs then passed parity. These failed attempts are retained in the evidence directory and are not included in the result table.
