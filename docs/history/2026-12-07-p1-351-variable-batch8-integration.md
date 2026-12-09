# P1.351 — Integrate batch8 into the variable-token API

The variable-token API now consumes full eight-token groups with batch8, then any remaining group of four with batch4, then individual tokens with single-token SSE2. Counts 1–17 pass exact parity against the individually validated projection; zero and overflowing token counts remain rejected. Batch8, batch4 and single-token tail widths 1–9 pass exact grouped-C parity, output guards and no-AVX audit locally and on T5500.

The updated size sweep used 5 warmups and 31 alternating paired samples per count, one thread pinned to logical CPU 0, warm-cache matrix, and the same exact eight-token fixture repeated cyclically for sizes above eight. The table reports variable API speedup over repeated single-token SSE2:

| Tokens | Ryzen 7 5700U | T5500 Xeon X5675 |
|---:|---:|---:|
| 1 | 1.011× | 0.992× |
| 2 | 1.000× | 1.000× |
| 3 | 0.992× | 1.002× |
| 4 | 1.341× | 1.248× |
| 5 | 1.245× | 1.190× |
| 6 | 1.191× | 1.152× |
| 7 | 1.175× | 1.128× |
| 8 | 1.503× | 1.388× |
| 9 | 1.423× | 1.331× |
| 10 | 1.347× | 1.288× |
| 11 | 1.296× | 1.257× |
| 12 | 1.460× | 1.337× |
| 13 | 1.412× | 1.304× |
| 14 | 1.343× | 1.276× |
| 15 | 1.317× | 1.253× |
| 16 | 1.469× | 1.389× |
| 17 | 1.455× | 1.356× |

The same runtime and benchmark binary hashes were used on both hosts. The eight-token path increases the eight-token variable API gain from the prior batch4-only results (P1.349) to 1.503× on Ryzen and 1.388× on T5500. Counts 1–3 remain effectively unchanged. This is an operator microbenchmark, not end-to-end model throughput.

T5500 GPU0 remained at 14,855 MiB/0%; GPU1 remained at 0 MiB/0% ([state](evidence/2026-12-07-p1-351-t5500-state.txt)). Evidence: [local validation](evidence/2026-12-07-p1-351-validation.json), [T5500 validation](evidence/2026-12-07-p1-351-validation-t5500.json), [Ryzen manifest/raw samples](evidence/2026-12-07-p1-351-ryzen5700u.json), and [T5500 manifest/raw samples](evidence/2026-12-07-p1-351-t5500.json).
