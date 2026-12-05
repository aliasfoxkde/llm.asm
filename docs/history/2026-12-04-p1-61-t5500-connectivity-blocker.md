# P1.61 T5500 SAFE_CPU baseline attempt: connectivity blocker

- **Date/time:** 2026-12-04 19:39 CDT.
- **Status:** blocked before target inventory; no benchmark or target-side command ran.
- **Target:** configured SSH alias `t5500`, resolving to `192.168.0.203:22`.
- **Observed:** SSH with BatchMode and an 8-second connection timeout returned `No route to host`. Direct ping transmitted one packet and received none. The source host route lookup pointed to `enp1s0` with source `192.168.0.201`. A second read-only SSH attempt routed through the reachable Fedora host also returned `No route to host`.
- **Safety:** No files were staged and no command was executed remotely. No GPU task ran. P0.7 physical V100 safety and P0.10 occupancy gates remain closed.
- **Existing evidence:** the [P1.5e2 T5500 Qwen3 SAFE_CPU baseline](2026-12-04-p1-5e2-t5500-baseline.md) remains valid historical evidence, but it was built from earlier source and does not satisfy a current-branch refresh.

## Evidence and unblock

The [original raw connectivity preflight](evidence/2026-12-04-p1-61-t5500-connectivity.txt) and [2026-12-05 reachability recheck](evidence/2026-12-05-p1-61-t5500-connectivity-recheck.txt) record commands and results. Retry after the T5500 route is restored; first repeat read-only host, CPU, memory, GPU occupancy, and tool inventory. Only then decide whether a CPU-only current-branch SAFE_CPU run can proceed.
