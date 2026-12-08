# P0.7 — audit of the historical 188 W V100 sample

**Date:** 2026-12-08  
**Scope:** reconcile the raw `nvidia-smi dmon` record with NVIDIA's documented power telemetry. This is a read-only source/evidence audit; no GPU workload or power-setting change was made.

## Evidence

The archived 32-layer GPU1 trace identifies the field as `pwr W`; the sample with `188` is GPU index 1, at 67% SM utilization and 14,221 MiB framebuffer use. The next sample was 65 W. The same record reports a 150 W current/requested limit before and after the run. See [raw 32-layer dmon output](evidence/2026-12-06-qwen4-v100-gpu1-ngl32-dmon.txt), [benchmark report](2026-12-06-qwen4-t5500-gpu1-baseline.md), and [read-only power recheck](evidence/2026-12-06-t5500-p0-7c-power-cap-recheck.txt).

NVIDIA documents `nvidia-smi dmon` power as watts and says default monitoring runs at one-second intervals. Its NVML reference says V100-era power usage is instantaneous on GA100 and older devices; NVIDIA's `nvidia-smi` guide defines instantaneous power draw as the last measured board draw. The power limit is a threshold at which the power-management algorithm acts; the configured 150 W value is not itself a physical inline wattmeter or proof that all observed instantaneous samples stay below 150 W.

## Result

The 188 W row is a genuine recorded instantaneous GPU-board power sample, not a column-unit or average-versus-instantaneous labeling error. The available record cannot establish whether the excursion reflects control response, measurement behavior, or a hardware/power-path issue. It still exceeds the configured value and the referenced 150 W graphics-slot rating, so this audit does **not** clear P0.7 or authorize additional GPU load.

The remaining acceptance evidence is physical: identify and document the installed PSU, SXM2 carrier, auxiliary power connections and slot routing, then reconcile the observed draw with those limits. Until then, the existing bounded reference results remain historical measurements only; no Volta stress test, hybrid scheduling experiment or new GPU benchmark is started.

## Sources

- NVIDIA, [`nvidia-smi` documentation: dmon sampling and power readings](https://docs.nvidia.com/deploy/nvidia-smi/index.html#dmon): default monitoring cadence and power units; definitions of instantaneous and ceiling readings.
- NVIDIA, [NVML `nvmlDeviceGetPowerUsage`](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html): power reading semantics, including instantaneous readings on GA100 and older architectures.
- NVIDIA, [NVML `nvmlDeviceGetPowerManagementLimit`](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html): the configured limit and power-management algorithm behavior.

## Validation

- Parsed the raw dmon header and the 188 W row directly from the archived trace.
- Compared the field and limit semantics with NVIDIA's primary documentation.
- No hardware state was changed; no GPU process was started.
