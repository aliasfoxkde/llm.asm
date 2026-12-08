# P0.7 — T5500 passive GPU availability refresh

**Captured:** 2026-12-08 20:50:59 UTC  
**Host:** T5500 at 192.168.0.203  
**Scope:** passive inventory only; no model inference or GPU context was started.

The nvidia-smi query reported GPU0 (UUID GPU-cdc2564a-ac60-dcd0-0664-580086167182) at 14,889 MiB, 38% utilization, 135.95 W and 79°C. GPU1 (UUID GPU-027a17b6-6c89-5218-6011-b90f4980362d) was at 0 MiB, 0%, 24.98 W and 41°C. See the [captured output](evidence/2026-12-08-p0-7-gpu-refresh/passive-gpu-snapshot.txt).

A second passive sample during the same inspection, at 20:46 UTC, showed GPU0 utilization/power/temperature changing while its 14,889 MiB allocation persisted. Treat these as instantaneous telemetry snapshots, not a benchmark or evidence that the historical 188 W sample has been reconciled. GPU0 remained associated with the user's long-running hosted server and was not exposed to any project command. GPU1 remains the only authorized project test target, subject to the exclusive lock and configured cap.

The requested ISTA-DASLab Qwen4 IQ3_XXS model already has a separate bounded full-offload GPU1 smoke recorded in [P0.19f.1](2026-12-08-qwen4-ista-gpu1-full-offload.md). Inkling has only the upstream GPU1 smoke recorded in [its report](2026-12-08-inkling-gpu1-smoke.md); no Inkling GPU0 run or GPU0 Inkling statistics exist.

**P0.7 remains open:** physical PSU/carrier/cabling qualification and the anomalous power sample remain unresolved. No sustained stress, dual-GPU run or GPU0 project workload was performed here.
