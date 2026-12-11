# P1.355 — Feature-major AVX2 activation staging

The P1.354 AVX2 candidate used eight scalar activation loads per input feature. This experiment stages the eight token-major activation vectors into checked feature-major scratch, so each feature step loads eight contiguous F32 values with one YMM load. The staged path is isolated behind the same AVX2 runtime gate and returns an allocation error before writing outputs if scratch allocation fails. Existing SSE2 APIs remain unchanged.

Both AVX2 variants pass all 3,072 outputs from the pinned layer-0 relative-position projection. Maximum absolute error against upstream and SSE2 is `1.23978e-5`. Synthetic widths 1, 2, 3, 4, 5, 7, 8 and 9 pass the independent grouped-C oracle within `2e-5` and preserve output guards.

Two independent paired runs on Ryzen 7 5700U, pinned to CPU 0 with five warmups and 31 paired samples each, compare SSE2 batch8, the P1.354 scalar-gather AVX2 candidate and feature-major staged AVX2:

| Run | SSE2 median | AVX2 gather median | AVX2 staged median | Staged speedup |
|---|---:|---:|---:|---:|
| 1 | 1.158 ms | 1.355 ms | 0.853 ms | 1.359× |
| 2 | 1.172 ms | 1.350 ms | 0.855 ms | 1.370× |

Staging is 26–27% faster in elapsed time than SSE2 for this fixture, after including allocation and transpose cost inside the measured call. The result clears the 5% promotion threshold and supports a separate generic runtime-dispatch integration task, P1.356.

On the T5500 Xeon X5675, runtime feature detection rejected both AVX2 entry points (status 2) and SSE2 matched all 3,072 outputs with maximum absolute error `1.90735e-6`. No GPU work was run; GPU0 remained 14,855 MiB allocated at 0% and GPU1 remained empty at 0% utilization.

## Evidence

- Ryzen parity/tail/guard checks: [validation JSON](evidence/2026-12-07-p1-355-validation.json)
- X5675 dispatch/SSE2 fallback: [validation JSON](evidence/2026-12-07-p1-355-t5500-validation.json)
- Run 1 manifest and samples: [JSON](evidence/2026-12-07-p1-355-local.json), [TSV](evidence/2026-12-07-p1-355-local-raw.tsv)
- Run 2 manifest and samples: [JSON](evidence/2026-12-07-p1-355-local-repeat2.json), [TSV](evidence/2026-12-07-p1-355-local-repeat2-raw.tsv)

**Limit:** one model-derived projection tensor and operator-only measurements; no complete model graph, end-to-end throughput or physical cache/DRAM claim.
