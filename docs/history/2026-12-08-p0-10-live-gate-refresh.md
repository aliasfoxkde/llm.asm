# P0.10 / P2.3 RTX runtime gate refresh

**Observed:** 2026-12-08 10:02:11 UTC on Fedora, while holding the repository GPU lock.
**Result:** blocked; no CUDA context, module load, or kernel launch occurred.

The RTX 5060 Ti (CC12.0, driver 615.71.09, PCI `00000000:01:00.0`) reported 15,126/16,311 MiB allocated and 98% utilization. Temperature was 43°C, reported power draw 5.54 W, and configured limit 180 W. The very low reported power does not change the occupancy result. Since the device is not idle, P0.10 and P2.3 remain blocked. See the [machine-readable snapshot](evidence/2026-12-08-fedora-p0-10-gate-refresh.json).
