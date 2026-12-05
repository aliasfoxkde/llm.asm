# P2.3 RTX baseline gate refresh

- **Date:** 2026-12-05 UTC (two Fedora samples at 2026-12-04 23:23:51 and 23:24:15 CDT).
- **Status:** blocked; no baseline run was started.
- **Method:** ran the repository's read-only `scripts/gpu_inventory.py` on Fedora while it held `~/LLM/.gpu.lock`. It queried `nvidia-smi`, PCI sysfs and `lspci`; it did not initialize CUDA, load a module or launch a kernel.
- **Result:** both samples found NVIDIA GeForce RTX 5060 Ti (CC 12.0, driver 615.71.09), 100% utilization and 15,015/16,311 MiB allocated. The device was not idle.
- **Decision:** P0.10 and P2.3 remain blocked. No benchmark or runtime task was run. The T5500 P0.7 physical gate also remains closed.
- **Evidence:** [lock-held inventory JSON](evidence/2026-12-05-fedora-p2-3-gate-refresh.json).

## Unblock condition

Repeat the passive check and run the P2.3 baseline only when the RTX is idle and the repository lock is held. V100 work additionally requires verified physical carrier, power and cooling integration and a separate CC7-compatible path.
