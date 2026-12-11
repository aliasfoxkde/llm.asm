# P0.10 / P2.3 RTX gate refresh — retained user allocation

**Observed:** 2026-12-08 10:16:55 UTC on Fedora with the repository GPU lock held.
**Result:** remains blocked; no CUDA context, module load, or kernel launch occurred.

The RTX 5060 Ti reported 0% utilization, but 15,126/16,311 MiB remained allocated. The lock-held compute-process query attributed 15,046 MiB to a running `basalt` process (PID 3632761). Temperature was 36°C. This is a retained user allocation, not an idle device; the remaining 1.2 GiB is insufficient justification to start a project workload. See the [machine-readable snapshot](evidence/2026-12-08-fedora-p0-10-gate-refresh-1016.json).
