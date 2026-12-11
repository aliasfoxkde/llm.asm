# P0.7 T5500 physical-readiness read-only refresh

**Date:** 2026-12-08 UTC. **Result:** blocker narrowed; physical/power qualification remains open. No stress test ran.

Read-only SMBIOS/PCI/NVIDIA inspection reconfirmed the host as Dell Precision T5500, board `0CRH6C` A02, and GPU1 as `10de:1db1` Tesla V100 SXM2 16GB at PCI `0000:04:00.0`. SMBIOS supplied no Type 39 power-supply record. The GPU PCI capability details were not readable to the unprivileged `lspci` invocation. The SMBIOS Boot Information structure reported “Firmware-detected hardware failure”; this observation is recorded without inferring a cause or connecting it to a particular reboot.

NVIDIA reported instantaneous idle draw 25.92 W, current/requested limit 150 W, default limit 300 W and maximum limit 300 W. A previous bounded telemetry sample recorded 188 W from `nvidia-smi dmon` despite the configured 150 W limit; therefore, the actual relationship between that sample and board limit enforcement remains unresolved. Current idle GPU1 was 0 MiB / 0%, 25.92 W and 42°C; GPU0 remained at its user-service allocation. No GPU workload ran during this inventory.

This improves identification but does not identify the installed PSU rating/part, carrier board, slot wiring, auxiliary power cabling or the interpretation of the earlier over-limit sample. It does not pass P0.7 and does not authorize sustained stress or dual-GPU operation. The user-provided cooling/cap assurance is retained as user context; the physical integration facts remain independently unverified.

Redacted raw inventory: [SMBIOS, PCI and NVIDIA capture](evidence/2026-12-08-p0-7-readonly-inventory.txt). Source-backed component envelope: [vendor reference recheck](../research/2026-12-08-t5500-v100-p0-7-vendor-source-recheck.md).
