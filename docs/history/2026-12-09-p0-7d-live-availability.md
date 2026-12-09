# P0.7d — Passive T5500 availability refresh

**Observed:** 2026-12-09 06:41:56 UTC on T5500 `192.168.0.203`. The nonblocking shared lock was available. GPU compute was idle at the sample instant, but GPU0 still held 14,889 MiB for hosted `llama-server` PID 1164. GPU1 was idle at 0 MiB / 0%, 25.46 W, 40°C, with the configured 150 W limit. No inference, CUDA context or device changes occurred.

This resolves the point-in-time availability question only. The user authorized T5500 GPU use, but the live query contradicts the assumption that the entire system has no resident user workload. Keep the hosted GPU0 process untouched and isolate project GPU1 work by UUID and lock. The existing P0.7 physical PSU/carrier/wiring and historical above-limit telemetry blockers remain unresolved; this read-only check does not clear stress or dual-GPU testing.

**Evidence:** [raw snapshot](evidence/2026-12-09-p0-7d-live-availability/snapshot.txt).
