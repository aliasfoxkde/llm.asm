# P1.358 — Runtime-dispatch warm/cold cache profile

Compared the generic runtime-dispatched eight-token API with explicit SSE2 using the same pinned layer-0 relative-position tensor (2,304 inputs, 384 output rows, 1.77 MB BF16 weights). The C harness validates both APIs against independent grouped-C and upstream outputs before timing. Five warmups and 31 rotating paired samples run on CPU 0. In cold mode, the harness flushes every CPUID-reported cache line of the weight matrix with CLFLUSH and MFENCE before starting the timer; flush cost is excluded.

| Host | Warm SSE2 | Warm dispatch | Warm ratio | Cold SSE2 | Cold dispatch | Cold ratio |
|---|---:|---:|---:|---:|---:|---:|
| Ryzen 7 5700U | 1.161 ms | 0.830 ms | 1.400× | 1.154 ms | 0.840 ms | 1.374× |
| Xeon X5675 | 2.722 ms | 2.723 ms | 1.000× | 2.750 ms | 2.750 ms | 1.000× |

The Ryzen retains a clear AVX2 NASM gain under both cache modes. T5500 has no AVX2 and remains on SSE2, with dispatch overhead below measurement resolution. Manifests capture CPU/cache state, affinity, thermal-zone availability, and GPU state. T5500 GPUs remained at 0% utilization; GPU0 held 14,855 MiB, GPU1 held 0 MiB.

## Evidence

- Ryzen manifest and raw samples: [JSON](evidence/2026-12-07-p1-358-local.json), [TSV](evidence/2026-12-07-p1-358-local-raw.tsv)
- T5500 manifest and raw samples: [JSON](evidence/2026-12-07-p1-358-t5500.json), [TSV](evidence/2026-12-07-p1-358-t5500-raw.tsv)

**Limit:** one CPU operator fixture; no end-to-end model inference or DRAM-traffic claim. The generic API is not yet connected to a production model graph; P1.359 traces that integration seam.
