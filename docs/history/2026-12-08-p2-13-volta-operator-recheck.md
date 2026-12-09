# P2.13 — Volta operator regression recheck

**Date:** 2026-12-08 UTC.  
**Status:** bounded operator parity passed on T5500 GPU1; P2.13 remains partial.  
**Source:** branch `planning/inkling-cpu-quant-hybrid-autotune`, source commit `03ee241`.

Re-ran the standalone Q8 decode matvec, ternary DP4A decode matvec, and ternary batched prefill matmul on visible GPU ordinal 0 with `CUDA_VISIBLE_DEVICES=1`, protected by `/home/mkinney/LLM/.gpu.lock`. The selected device identified itself as CC7.0 at PCI `0000:04:00.0` (Tesla V100-SXM2-16GB).

All three kernels matched their independent CPU oracles. Q8_0×FP32 over 37 rows and K=2048 had maximum absolute/relative errors `1.1097636e-06` / `7.6224842e-07`. The ternary matvec had maximum absolute error `0.00012207031` over 37 rows, including five tail rows. The three-token ternary batched matmul had the same maximum error and tail coverage. Raw outputs and before/after GPU telemetry are in [the evidence directory](evidence/2026-12-08-gpu-volta-operator-recheck/); exact PTX hashes and measurements are in its manifest.

GPU0 stayed at 14,855 MiB and 0% utilization. GPU1 returned to 0 MiB and 0% utilization at 44°C; its configured power limit remained 150 W. This confirms only the isolated operators. It adds no throughput result, full ternary model claim, long-context/KV regression, sustained reliability result, or Qwen4/Inkling support. P2.13 remains partial.
