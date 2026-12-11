# P1.437 — Layer-4 expert FFN CPU baseline

**Date:** 2026-12-07. **Result:** repeatable, CPU-only native baseline completed on SWARMONE and T5500 for the pinned P1.436 graph slice.

The C benchmark replays the same eight captured positions, 64 selected routes and 33 expert slices through project IQ2_XXS gate/up, SiTU, IQ4_NL down, route weighting and aggregation. Each host used three warm-ups and 11 measured iterations, pinned to logical CPU0, one native worker, OpenMP/OpenBLAS/MKL thread counts set to one, and `CUDA_VISIBLE_DEVICES` empty. The baseline source commit is `f9f8629`; both hosts used the same no-AVX native binary, prepared input bundle and actual weight exports.

| Host | CPU | Gate/up median | SiTU | Down | Weighting | Aggregation | Total median (MAD) | Routes/s | Graph positions/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SWARMONE | Ryzen 7 5700U, 8 cores/16 threads | 3,160.9 ms | 2.03 ms | 347.3 ms | 0.087 ms | 0.409 ms | 3,517.1 ms (21.44 ms) | 18.20 | 2.275 |
| T5500 | Xeon X5675, 6 cores/12 threads | 2,410.4 ms | 4.44 ms | 381.9 ms | 0.167 ms | 0.522 ms | 2,797.4 ms (2.03 ms) | 22.88 | 2.860 |

These positions/s are captured positions processed through one FFN layer. They are not generated-token/s or full-model inference throughput. Gate/up accounts for about 89.9% of the SWARMONE chain median and 86.2% on T5500, so P1.438 targets the IQ2_XXS operator. Both hosts used one worker at approximately 100% of one core; peak RSS was 98,804 KiB on SWARMONE and 98,944 KiB on T5500. The 11-run median absolute deviation was 0.61% of total latency locally and 0.073% on T5500.

All benchmark iterations passed the P1.436 output gate. Maximum absolute errors were `2.8610e-6` (SiTU) on SWARMONE and `1.4305e-6` (SiTU) on T5500; gate/up, down, weighting and aggregation were exact. The local pre-run load average was 10.21 on 16 logical CPUs; T5500 was 0.23 on 12, so the cross-system numbers are measurements of these host states, not a general CPU ranking. CPU0 frequency was sampled before the run only (2.330 GHz local, 1.596 GHz T5500); temperature telemetry was unavailable. The local host had no `nvidia-smi`. T5500's V100 GPU0 had 14,855 MiB allocated, GPU1 had 0 MiB, and both reported 0% utilization before and after. No GPU work occurred.

The Make target passed end to end after a comparator-only bug fix. It regenerates the capture, reruns P1.436 parity, audits the no-AVX binary, measures both hosts and checks exact input/build identity plus bounded output parity. The timed executable is C linked to project-owned C/NASM libraries; Python only prepares capture data and collects/summarizes manifests.

Evidence: [SWARMONE manifest](evidence/2026-12-07-p1-437-swarmone-manifest.json), [T5500 manifest](evidence/2026-12-07-p1-437-t5500-manifest.json), [SWARMONE raw samples](evidence/2026-12-07-p1-437-swarmone-raw.csv), [T5500 raw samples](evidence/2026-12-07-p1-437-t5500-raw.csv), [native run log](evidence/2026-12-07-p1-437-swarmone-stderr.txt), [T5500 native run log](evidence/2026-12-07-p1-437-t5500-stderr.txt), and [cross-host parity result](evidence/2026-12-07-p1-437-parity.json).
