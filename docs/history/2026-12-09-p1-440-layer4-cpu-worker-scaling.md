# P1.440 — Layer-4 Inkling CPU route-worker scaling

**Captured:** 2026-12-09 05:21 UTC  
**Repository:** `aliasfoxkde/llm.asm`, branch `planning/inkling-cpu-quant-hybrid-autotune`  
**Host:** Dell Precision T5500, Xeon X5675, six physical cores / twelve logical CPUs  
**Status:** accepted for a fixed, benchmark-only layer-4 CPU slice. No production scheduler or full-model execution is claimed.

## Result

The project-owned benchmark now runs independent expert routes across pinned CPU workers while preserving the source-ordered aggregation stage. On the T5500, six workers produced the best tested throughput: **774.93 captured routes/s**, 4.88× the paired one-worker baseline. Twelve workers were slightly slower at 768.34 routes/s while using 8.99 CPU-equivalent cores, so this workload does not benefit from SMT workers beyond the six physical cores.

Each iteration processes one fixed captured layer-4 FFN slice: eight graph positions and 64 selected expert routes. These rates are **not generated tokens/s**. The benchmark does not execute the full Inkling graph or runtime.

| Pinned workers | Median slice time | MAD | Paired speedup vs 1 worker | Routes/s | CPU-equivalent cores | Peak RSS | Max abs error |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 401.348 ms | 0.341 ms | 1.000× | 159.46 | 1.00 | 98,944 KiB | 1.43e-6 |
| 2 | 207.707 ms | 0.262 ms | 1.934× | 308.13 | 1.94 | 99,072 KiB | 1.43e-6 |
| 3 | 148.280 ms | 0.748 ms | 2.712× | 431.62 | 2.76 | 98,816 KiB | 1.43e-6 |
| 4 | 108.854 ms | 0.247 ms | 3.684× | 587.94 | 3.71 | 98,944 KiB | 1.43e-6 |
| 6 | **82.588 ms** | 0.427 ms | **4.880×** | **774.93** | 5.00 | 98,816 KiB | 1.43e-6 |
| 12 | 83.296 ms | 1.039 ms | 4.818× | 768.34 | 8.99 | 98,176 KiB | 1.43e-6 |

Each multi-worker setting was compared with one worker in seven interleaved pairs. The one-worker baseline therefore has 35 samples across the five comparisons; each candidate has seven. The reported paired speedup is the median of the per-pair ratios. IQ2_XXS and IQ4_NL both explicitly reported SSSE3 selection for every accepted sample.

Gate/up, down projection, route weighting and aggregation matched the pinned reference bitwise. SiTU's largest absolute difference was `1.43051147e-6`, within the existing `1e-3` parity gate. All candidate modes passed that gate.

## Runner and validation

The native benchmark accepts an optional worker count, divides route indices into disjoint ranges, pins each worker to a distinct CPU from the allowed affinity set, and keeps final route aggregation on the calling thread in source order. Each worker owns its Q8_0 temporary buffer; the Q8_K activation blocks are prepared once per captured position and then shared read-only. The default one-worker invocation remains supported.

The benchmark source was compiled with `-pthread`, `-march=x86-64`, and explicit AVX/FMA/F16C exclusions. The binary passed the repository's no-AVX audit. Six deterministic checks cover CPU-list parsing, native result/parity parsing, rejection of a parity failure, median/MAD calculations, pairwise speedup summaries, and the retained evidence manifest. The corrected T5500 smoke printed `selected_isa iq2_xxs=ssse3 iq4_nl=ssse3` with all output stages within tolerance.

A separate seven-pair A/B compared the corrected one-worker runner against the P1.439 runner on the same CPU0, with the same bundle and SSSE3 route. Median total times were 402.538 ms (P1.439) and 401.892 ms (P1.440); the ratio was 1.0019× in favor of the corrected runner, within ordinary noise. This confirms the route-parallel benchmark retains the one-worker performance path.

The first attempted matrix had an argument-parsing defect: when a worker count was supplied, the requested IQ4 ISA was not parsed and the scalar path ran. The A/B comparison caught the roughly 1.8× regression. That failed matrix and its raw samples remain under [diagnostic-scalar-fallback evidence](evidence/2026-12-09-p1-440-scaling/diagnostic-scalar-fallback/). Parsing now handles the IQ4 argument whenever present, and the native runner prints its selected ISAs so a scalar fallback cannot be mistaken for the optimized path.

## T5500 state

The benchmark used CPUs 0–11: cores 0–5 are six physical cores, and CPUs 6–11 are their SMT siblings. Before the run, host load averages were 0.047/0.141/0.219. Peak process RSS across samples was about 96–97 MiB. The post-run host snapshot reported 82 GiB available of 94 GiB and CPU temperatures between 19°C and 27°C. The post-run per-CPU frequency snapshot ranged from 1.596 to 2.376 GHz; it was taken after the benchmark, not synchronized to samples, so it is not used to normalize the results.

No GPU workload ran. GPU0 remained at 14,889 MiB and 0% utilization before and after; GPU1 remained at 0 MiB and 0%. Both configured GPU power limits remained 150 W. The same snapshots are in the machine-readable manifest. This task did not change GPU clocks, power settings, model server processes, or GPU visibility for any existing process.

## Evidence and limits

- [Machine-readable manifest and paired results](evidence/2026-12-09-p1-440-scaling/manifest.json)
- [All 70 raw samples](evidence/2026-12-09-p1-440-scaling/raw/)
- [Corrected two-worker ISA/parity smoke](evidence/2026-12-09-p1-440-scaling/worker-2-smoke.stderr)
- [Same-host corrected runner A/B samples](evidence/2026-12-09-p1-440-scaling/optimized-ab/)
- [Retained failed scalar-fallback attempt](evidence/2026-12-09-p1-440-scaling/diagnostic-scalar-fallback/)
- [Native benchmark source](../../scripts/reference/inkling_layer4_moe_project_bench.c) and [interleaved matrix driver](../../scripts/benchmark_inkling_layer4_moe_scaling.py)

This is a thread-scaling measurement for one captured operator branch with the P1.437 pinned inputs. It does not prove a multi-threaded Inkling runtime, model generation throughput, model quality, GPU execution, or a production worker-pool policy. The measured harness creates and joins worker threads for each projection stage; a persistent pool may have different overhead and requires its own validated implementation and measurements.
