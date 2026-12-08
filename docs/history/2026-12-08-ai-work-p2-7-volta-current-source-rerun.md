# AI work record — P2.7 V100 smoke rerun

- **Task:** Rerun the bounded Volta PTX functional smoke against checked-in source.
- **Skills:** `hardware-inventory`, `benchmarking`, `docs-maintenance`.
- **Tools:** GCC on T5500, CUDA 12.9 headers, CUDA Driver API 580.196.07, SSH to `192.168.0.203`, `nvidia-smi`, shared GPU lock, Git and docs checks.
- **Result:** UUID-pinned GPU1/PCI `04:00.0` CC7.0 smoke passed all 16 values; post-run memory returned to 0 MiB, GPU0 remained unchanged, and lock released.
- **Scope:** Functional smoke only; no performance result and no change to P0.7 physical qualification.
- **Evidence:** [report](2026-12-08-p2-7-volta-current-source-rerun.md), [raw output and telemetry](evidence/2026-12-08-p2-7-volta-current-source/run.txt).
