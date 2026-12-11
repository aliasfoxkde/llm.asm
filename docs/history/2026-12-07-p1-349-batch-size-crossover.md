# P1.349 — Variable-batch BF16 projection crossover

Measured the checked variable-token API against repeated single-token SSE2 for token counts 1–9 on the same captured layer-0 fixture. The matrix remained warm in cache. Each count used 5 warmups and 31 alternating-order paired samples, pinned to logical CPU 0. Both paths passed exact grouped-C preflight and the upstream tolerance. The ninth activation/output repeats token 0 because the pinned capture contains eight tokens.

| Tokens | Ryzen single | Ryzen batch | Ryzen speedup | X5675 single | X5675 batch | X5675 speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.216 ms | 0.216 ms | 1.000× | 0.470 ms | 0.470 ms | 1.000× |
| 2 | 0.426 ms | 0.425 ms | 1.001× | 0.943 ms | 0.943 ms | 1.000× |
| 3 | 0.636 ms | 0.638 ms | 0.997× | 1.413 ms | 1.416 ms | 0.998× |
| 4 | 0.846 ms | 0.630 ms | 1.343× | 1.887 ms | 1.510 ms | 1.249× |
| 5 | 1.059 ms | 0.839 ms | 1.262× | 2.356 ms | 1.981 ms | 1.189× |
| 6 | 1.277 ms | 1.053 ms | 1.213× | 2.831 ms | 2.456 ms | 1.153× |
| 7 | 1.480 ms | 1.263 ms | 1.171× | 3.301 ms | 2.924 ms | 1.129× |
| 8 | 1.700 ms | 1.262 ms | 1.348× | 3.773 ms | 3.017 ms | 1.251× |
| 9 | 1.909 ms | 1.472 ms | 1.297× | 4.245 ms | 3.491 ms | 1.216× |

The results show no meaningful benefit below four tokens, and a consistent gain from four onward. Keep the group-of-four policy; use the single-token path for 1–3 tokens. These timings are CPU operator microbenchmarks, not model tok/s. Run manifests contain host details, affinity, process utilization, hashes, raw samples and P10–P90 ranges.

Evidence: [Ryzen manifest/raw samples](evidence/2026-12-07-p1-349-ryzen5700u.json), [T5500 manifest/raw samples](evidence/2026-12-07-p1-349-t5500.json), and [T5500 GPU state](evidence/2026-12-07-p1-349-t5500-state.txt).
