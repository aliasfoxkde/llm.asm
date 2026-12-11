# P1.344 — BF16 scalar projection microbenchmark

Measured the same pinned layer-0 relative projection fixture on the Ryzen 7 5700U and T5500 Xeon X5675. Each timed sample runs eight 384×2304 projections with the 1,769,472-byte weight repeatedly resident in cache. Both backends receive five warmups and 31 interleaved A/B samples in one process, pinned to logical CPU 0. Before timing, the C oracle must exactly match assembly and both must match the upstream fixture within `2e-4`. The benchmark uses `CLOCK_MONOTONIC_RAW`, records process CPU time, and preserves every paired sample.

| Host | Backend | Median per 8-token set | p10–p90 | Projected tokens/s* | Nominal GFLOP/s | CPU use |
|---|---|---:|---:|---:|---:|---:|
| Ryzen 7 5700U, 4.045 GHz sampled, powersave | NASM scalar | 6.677 ms | 6.378–7.087 ms | 1,198 | 2.12 | 99.7% |
| Ryzen 7 5700U | C oracle | 5.466 ms | 5.179–5.816 ms | 1,464 | 2.59 | 99.9% |
| Xeon X5675, 3.059 GHz sampled, ondemand | NASM scalar | 15.469 ms | 15.462–15.474 ms | 517 | 0.915 | 100.0% |
| Xeon X5675 | C oracle | 18.613 ms | 18.605–18.617 ms | 430 | 0.761 | 100.0% |

*Projected token rate is for the isolated projection operator over these eight inputs; it is not model inference throughput. The scalar assembly/C median ratio is `0.819×` on the Ryzen and `1.203×` on X5675. The NASM implementation therefore remains a useful X5675 baseline but is not a speed win on both machines. The large T5500 throughput difference is expected from its older CPU and the same baseline x86-64 binary; no compiler-specific code generation was added for either host.

Both runs used one thread, logical CPU 0, no AVX, and the same shared runtime/benchmark binaries. Model/source/binary hashes, CPU flags/topology, frequency governor, RAM/cgroup data, raw samples and manifests are retained in the linked evidence. The T5500 CPU thermal sensor was not exposed in the recorded sysfs view; the benchmark is CPU-only and did not use either GPU. T5500 GPU0 remained at the user's existing workload (14,855 MiB, 0% at the post-run sample); GPU1 was idle (0 MiB, 0%).

- [Ryzen run manifest](evidence/2026-12-07-p1-344-ryzen5700u.json) and [raw samples](evidence/2026-12-07-p1-344-ryzen5700u-raw.tsv)
- [T5500 run manifest](evidence/2026-12-07-p1-344-t5500.json), [raw samples](evidence/2026-12-07-p1-344-t5500-raw.tsv), and [GPU state](evidence/2026-12-07-p1-344-t5500-state.json)
- [Benchmark harness](../../scripts/reference/inkling_bf16_projection_bench.c) and [manifest builder](../../scripts/benchmark_inkling_bf16_projection.py)

An initial T5500 launch failed before timing because the benchmark executable encoded a checkout-relative shared-library path; it produced no measurement. After switching to an `$ORIGIN` library lookup, the same binary passed on both hosts. An early derived GFLOP/s report used an incorrect unit multiplier and was discarded; the committed manifests use corrected units.

**Boundary:** cached, single-thread projection microbenchmark only. It does not represent full model latency or end-to-end throughput. **Next:** P1.345 adds an SSE2 candidate and compares it to these scalar runs with the same fixture and protocol.
