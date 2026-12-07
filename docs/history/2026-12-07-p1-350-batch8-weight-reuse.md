# P1.350 — Eight-token SSE2 BF16 weight reuse

Added an experimental eight-token NASM SSE2 projection API that loads each four-weight BF16 vector once and reuses it across eight token activations. It keeps eight FP32 lane accumulators and reduces them using the same fixed order as the grouped C oracle. Scalar tails support widths not divisible by four. The existing variable batch API was not changed in this task.

The eight-token path matches grouped C exactly for all 3,072 captured outputs and stays within `1.907349e-6` of upstream. Tail widths 1–9, invalid contracts, output guards, and no-AVX audits pass locally and on T5500. Both hosts ran 5 warmups and 31 alternating paired samples, one thread pinned to CPU 0, comparing one batch8 call against two batch4 calls on a warm 1.77 MB matrix.

| Host | Two batch4 calls | Batch8 | Speedup |
|---|---:|---:|---:|
| Ryzen 7 5700U | 1.288 ms | 1.176 ms | 1.096× |
| Xeon X5675 (T5500) | 3.016 ms | 2.723 ms | 1.108× |

P10–P90 for batch8 was 1.145–1.260 ms on Ryzen and 2.720–2.731 ms on X5675. Both hosts used byte-identical runtime and benchmark binaries. T5500 GPU0 remained at 14,855 MiB/0%; GPU1 remained at 0 MiB/0% ([state](evidence/2026-12-07-p1-350-t5500-state.txt)). This is still an isolated projection microbenchmark, not end-to-end model throughput.

Evidence: [local validation](evidence/2026-12-07-p1-350-validation.json), [T5500 validation](evidence/2026-12-07-p1-350-validation-t5500.json), [Ryzen manifest/raw samples](evidence/2026-12-07-p1-350-ryzen5700u.json), and [T5500 manifest/raw samples](evidence/2026-12-07-p1-350-t5500.json).
