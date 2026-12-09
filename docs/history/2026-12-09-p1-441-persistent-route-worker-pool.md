# P1.441 — Persistent route-worker pool comparison

**Measured:** 2026-12-09 05:48–05:54 UTC on T5500 (`192.168.0.203`). **Result:** the persistent pool improved the fixed layer-4 Inkling FFN slice in two full interleaved runs. At six workers it reduced median slice time by 6.12% and end-to-end subprocess time by 3.69% versus creating/joining route workers at each projection stage. The existing spawn/join mode remains the benchmark default; this is not a production scheduler decision.

## Method

The comparison reused the pinned P1.437 bundle (SHA-256 `0ef5767117f15df940989353a1af3304f9e07df84c182d87cf258777c44da114`) and the same compiled project runner in both runs. Each run tested worker counts 1/2/3/4/6/12 and both `spawn` and `pool` modes, with two warmups and seven interleaved pairs per worker count. Each sample executed the same eight graph positions and 64 expert routes. The worker-pool threads persist across both projection stages, warmups and the measured iteration; each worker is pinned once at startup. The caller executes route zero's partition. The spawn/join implementation remains the control.

There are 140 samples per run and 280 total. CUDA was hidden from each measured process. Every accepted sample selected SSSE3 for IQ2_XXS and IQ4_NL. The project C build used `-O2`, warnings as errors, disabled auto-vectorization, `-pthread`, `-march=x86-64`, and explicit AVX/FMA/F16C exclusions.

## Results

The table shows per-run median stage time and the paired pool-over-spawn speedup across all 14 pairs. Process-wall time includes process launch, input loading, pool initialization, warmups, one measured iteration and teardown.

| Workers | Spawn slice ms (run 1 / 2) | Pool slice ms (run 1 / 2) | Pool slice speedup, median ± MAD | Process-wall speedup, median ± MAD |
|---:|---:|---:|---:|---:|
| 2 | 208.016 / 208.406 | 204.245 / 204.165 | 1.0174× ± 0.0018 | 1.0122× ± 0.0056 |
| 3 | 148.123 / 148.953 | 144.417 / 144.373 | 1.0271× ± 0.0051 | 1.0119× ± 0.0082 |
| 4 | 109.575 / 109.822 | 105.358 / 105.441 | 1.0408× ± 0.0052 | 1.0127× ± 0.0116 |
| 6 | 80.995 / 82.155 | **77.103 / 77.120** | **1.0612× ± 0.0196** | **1.0369× ± 0.0179** |
| 12 | 85.398 / 86.200 | 80.469 / 80.649 | 1.0665× ± 0.0169 | 1.0228× ± 0.0091 |

Six pool workers were fastest at about **830 captured routes/s** in each run. The six-worker pool used 5.34–5.37 CPU-equivalent cores and peaked at 98,560 KiB RSS. Twelve pool workers were slower (about 794–795 routes/s) while using 9.36–9.48 CPU-equivalent cores. The six-worker pool therefore remains the best setting measured for this fixed slice; its rates are not generated tokens/s.

The 14-pair pool-over-spawn median exceeds twice its paired MAD at every tested multi-worker count. At six workers the gain repeated in both independent matrices: 5.05% and 6.47% lower median slice time, plus 3.49% and 3.89% lower process-wall time. Pool startup is included in the process-wall comparison, so the result is not solely the cost of the timed route phases.

All stage outputs passed the `1e-3` gate. SiTU had the largest error at `1.43051147e-6`; gate/up, down, weighting and aggregation outputs were bitwise equal to their pinned captures. The invalid-bundle fault-injection exited with the expected error after pool creation and left no runner process. The binary passed the no-AVX audit.

## T5500 observations and limits

The X5675 exposed six physical cores and twelve logical CPUs; the matrix pinned the allowed CPUs 0–11. Host load rose during the CPU benchmark and returned toward idle afterward. Both GPUs were unchanged: GPU0 retained 14,889 MiB with 0% sampled utilization; GPU1 stayed at 0 MiB / 0%. No GPU computation ran.

This is a benchmark-only operator slice, not a full Inkling graph or generated-token result. The pool remains opt-in in the harness; no default inference worker policy changed. The run does not resolve the T5500's separate P0.7 physical GPU power-path blocker.

## Evidence

- [Two-run aggregate and source identity](evidence/2026-12-09-p1-441-worker-pool/)
- [Run 1 manifest and 140 raw samples](evidence/2026-12-09-p1-441-worker-pool/manifest.json)
- [Run 2 manifest and 140 raw samples](evidence/2026-12-09-p1-441-worker-pool/repeat-2-manifest.json)
- [Combined paired summary](evidence/2026-12-09-p1-441-worker-pool/repeat-summary.json)
- [Control/pool parity smoke and error-path shutdown](evidence/2026-12-09-p1-441-worker-pool/smoke-check.txt), [error-path output](evidence/2026-12-09-p1-441-worker-pool/pool-error-shutdown.txt)
- [Benchmark implementation](../../scripts/reference/inkling_layer4_moe_project_bench.c), [matrix driver](../../scripts/benchmark_inkling_layer4_moe_scaling.py), and [evidence verifier](../../scripts/test_p1_441_worker_pool_evidence.py)
