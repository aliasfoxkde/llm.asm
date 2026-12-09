# P1.347 — Four-token SSE2 BF16 weight reuse

The new `inkling_bf16_project_batch4_sse2` entry point processes four token-major activations together. For each output row, it loads each four-weight BF16 vector once, rounds four activation vectors to BF16, widens them, and accumulates four projections in parallel. Scalar tails handle widths not divisible by four. Existing single-token SSE2 remains the default for single-token calls.

The batch4 implementation matches the grouped C oracle exactly across all 3,072 captured values and stays within `1.907349e-6` of upstream. Synthetic tail widths 1–9, invalid descriptors, and output guard words pass. The shared library and benchmark contain no VEX/AVX instructions.

## Paired measurements

The fixed fixture contains eight tokens and one warm 1.77 MB matrix. Each host ran 5 warmups and 31 alternating-order samples, pinned to logical CPU 0. The comparison is two batch4 calls against eight calls to the default single-token SSE2 API. Both paths pass exact grouped-C preflight and upstream tolerance.

| Host | Repeated single-token SSE2 | Batch4 SSE2 | Speedup |
|---|---:|---:|---:|
| Ryzen 7 5700U | 1.715 ms/eight projections | 1.262 ms | 1.359× |
| Xeon X5675 (T5500) | 3.772 ms/eight projections | 3.016 ms | 1.251× |

SSE2 batch CPU utilization was 99.40% on the Ryzen and 100.02% on the X5675. P10–P90 was 1.257–1.274 ms and 3.015–3.024 ms, respectively. Both hosts used byte-identical runtime and benchmark binaries. This is an isolated CPU projection microbenchmark; it is not end-to-end model tok/s.

T5500 GPU0 remained at 14,855 MiB/0%; GPU1 remained at 0 MiB/0%. See [post-run GPU state](evidence/2026-12-07-p1-347-t5500-state.txt).

Evidence: [local validation](evidence/2026-12-07-p1-347-validation.json), [T5500 validation](evidence/2026-12-07-p1-347-validation-t5500.json), [Ryzen manifest/raw samples](evidence/2026-12-07-p1-347-ryzen5700u.json), and [T5500 manifest/raw samples](evidence/2026-12-07-p1-347-t5500.json).
