# P0.7 — T5500 availability refresh, 07:16 UTC

At 2026-12-09 07:16 UTC, a read-only SSH check to `192.168.0.203` found the host available (load average 0.02/0.60/0.99; 82 GiB RAM available). GPU0 remained assigned to the hosted `llama-server` PID 1164, retaining 14,889 MiB at 0% instantaneous utilization, 44.94 W and 51 C. GPU1 was idle at 0 MiB / 0%, 25.46 W and 41 C. The shared GPU lock was available.

This contradicts the current claim that no workload is using the T5500: GPU0's hosted process was still alive. No process was stopped or changed, and no benchmark was started. GPU1 remains the available device for bounded runs under the existing authorization and exact UUID routing. P0.7 is still open because the physical PSU/carrier/cabling route is unidentified and previous samples exceeded the configured 150 W limit.

**Evidence:** [sanitized passive snapshot](evidence/2026-12-09-p0-7-t5500-availability-0716.txt).
