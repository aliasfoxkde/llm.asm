# P1.352 — Warm and controlled cold-cache BF16 profile

Compared eight repeated single-token SSE2 calls with the integrated variable-token batch API for the same eight captured projections. The fixed BF16 weight matrix is 1.77 MB. Warm runs execute an untimed call of the selected backend before timing. Cold runs issue `CLFLUSH` for every weight-matrix cache line and `MFENCE` immediately before timing; flush time is excluded. Activations are not flushed. Each host used 5 warmups and 31 rotating samples, pinned to logical CPU 0. Both paths pass exact grouped-C parity and upstream tolerance before measurement.

| Host | Cache mode | Repeated single | Variable batch | Batch speedup |
|---|---|---:|---:|---:|
| Ryzen 7 5700U | Warm | 1.707 ms | 1.158 ms | 1.474× |
| Ryzen 7 5700U | Cold weights | 1.720 ms | 1.150 ms | 1.495× |
| Xeon X5675 (T5500) | Warm | 3.772 ms | 2.723 ms | 1.385× |
| Xeon X5675 (T5500) | Cold weights | 3.807 ms | 2.750 ms | 1.385× |

The captured weight matrix is larger than L2 on both hosts (512 KiB on Ryzen, 256 KiB on X5675) and smaller than their recorded L3 caches (4 MiB and 12 MiB). Therefore the cold mode tests a cold matrix start followed by natural reuse during the eight-token operation; it does not model a matrix larger than last-level cache or continuous cache contention. Cold start changes end-to-end operator time by less than 1% here, and weight reuse remains beneficial. This supports the batch path for the measured workload but does not establish behavior for larger matrices.

T5500 GPU0 remained at 14,855 MiB/0%; GPU1 remained at 0 MiB/0% ([state](evidence/2026-12-07-p1-352-t5500-state.txt)). Evidence: [Ryzen manifest/raw samples](evidence/2026-12-07-p1-352-ryzen5700u.json), [T5500 manifest/raw samples](evidence/2026-12-07-p1-352-t5500.json). Manifests record cache hierarchy, CLFLUSH line size and all source/binary hashes.
