# P3.6a — Exploratory V100 mapped-read microbenchmark

**Date:** 2026-12-08 UTC
**Status:** bounded correctness and comparative measurements passed; P3.6 overall remains partial.

The test-only CUDA Driver API benchmark compared a V100 kernel reading selected 256-byte rows directly from a read-only, mapped 8 MiB host file with CPU row gather followed by a synchronous H2D copy into a bounded pinned staging lease and the same row-checksum kernel. It exercised hot 64 KiB, sequential 2 MiB and deterministic random 8 MiB selections, with 8,192 queries per case. Each path had a warm-up and the benchmark checked exact checksum parity before reporting timings.

The measured direct path was faster in this single session. That result is exploratory: a constrained-choice CPU evaluation pilot was still active on CPUs 0–5, and the T5500 presents those CPUs as SMT siblings of CPUs 6–11. The host process had no explicit affinity. The CPU gather, driver and launch overhead measurements therefore do not represent an isolated host. The test uses a synthetic table and query generator; it is not a Qwen4 table trace or inference path. Logical GB/s counts only 256 payload bytes per row and is not PCIe wire bandwidth.

## Results

| Query pattern | Direct mapped median | Direct ns/query | Logical payload rate | Gather + H2D median | Staged ns/query | Direct/staged ratio |
|---|---:|---:|---:|---:|---:|---:|
| hot 64 KiB | 306.516 µs | 37.42 | 6.842 GB/s | 728.311 µs | 88.91 | 2.38× |
| sequential 2 MiB | 353.577 µs | 43.16 | 5.931 GB/s | 764.060 µs | 93.27 | 2.16× |
| random 8 MiB | 353.671 µs | 43.17 | 5.930 GB/s | 911.477 µs | 111.26 | 2.58× |

Raw sample values and hardware state are preserved in the [validation transcript](evidence/2026-12-08-p3-6a-v100-mapped-read-benchmark/validation.txt), with machine-readable summary in its [manifest](evidence/2026-12-08-p3-6a-v100-mapped-read-benchmark/manifest.json). Source: `01-qwen3-inference/test_pinned_staging_cuda.c`, SHA-256 `8ee797a9ab747550232819a2e1562adac3ec2e4cbf8a666ab672eabd23b63bc6`. The rerun remote executable SHA-256 was `021c77c3baead42267d715fee30533caa10c2e3fed8d636444264c555a95f671`.

## Method and boundary

- T5500 address: `192.168.0.203`; only GPU1 UUID `GPU-027a17b6-6c89-5218-6011-b90f4980362d` was visible under exclusive `/home/mkinney/LLM/.gpu.lock`.
- Device: Tesla V100-SXM2-16GB, CC 7.0. GPU1 started at 0 MiB, 0%, 25.92 W, 41 °C and ended at 0 MiB, 6%, 45.45 W, 43 °C. Configured power limit was 150 W. GPU0 was hidden.
- Source table: synthetic deterministic bytes, 8 MiB, read-only mapped; no model weights or production table were accessed.
- Query count: 8,192 per pattern, 2 MiB of selected row payload. The staged route gathers those rows into a 2 MiB bounded staging lease.
- Direct timing includes the kernel launch and device synchronization. Staged timing includes CPU gather, synchronous H2D transfer, kernel launch and synchronization. Index upload and checksum output download are excluded from both timed intervals; output is downloaded for parity validation.
- Direct route uses five timed samples; staged route uses three. Reported center is the median. These sample counts are exploratory, not a statistically qualified benchmark suite.
- Driver context, file mapping and source registration are created before timing. The row kernel performs checksum work to verify that bytes are read; this is not a model operator.

## Acceptance and follow-up

P3.6a acceptance is limited to deterministic access patterns, correct parity, recorded raw measurements, warm-up and safe UUID/lock routing. It passes. P3.6 remains open until P3.6b repeats after the CPU pilot releases its cores, compares repeated sessions and uses a model-derived access trace. RTX measurement is gated by P0.10. No cache/staging policy is selected from this measurement, and no inference integration or end-to-end speedup is claimed.

See the [CUDA read-only mapping research](../research/2026-12-08-cuda-mapped-readonly-host-pages.md), [Phase 3 task status](../tasks/phase-3-shared-memory-expert-residency.md), and the [raw evidence](evidence/2026-12-08-p3-6a-v100-mapped-read-benchmark/).
