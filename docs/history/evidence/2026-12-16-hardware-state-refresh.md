# Hardware state refresh — 2026-12-16

**Purpose:** Record durable hardware/OS changes since the P0/P4 baselines so task
gates and calibration references are not silently stale. This is a state record,
not a benchmark result.

## Host: swarmone (formerly documented as "fedora")

The host previously documented as `fedora` (Intel i5-13600K, RTX 5060 Ti,
Fedora 44) is now a different machine. Observed 2026-12-16:

| Field | Documented baseline | Current observation |
|---|---|---|
| Host alias | fedora | swarmone |
| OS | Fedora Linux 44 Workstation | Debian GNU/Linux 13 (trixie) |
| Kernel | 7.2.9-200.fc44.x86_64 | 6.12.107+deb13-amd64 |
| CPU | Intel Core i5-13600K (6P+8E, 20 threads) | AMD Ryzen 7 5700U (8 Zen 2 cores, 16 threads, homogeneous) |
| GPU | NVIDIA GeForce RTX 5060 Ti (CC 12.0) | none (no NVIDIA device on PCI) |
| RAM | 32 GB | 32 GB (33,004,937,216 bytes) |
| Toolchain | gcc 16.2.1 / nasm 3.02 / ld 2.46.1 / py 3.14.8 | gcc 14.2.0 / nasm 2.16.03 / ld 2.44 / py 3.13.5 |

Consequences:

- **P0.10 / P0.11 (GPU gates):** the documented GPU target is absent on this
  host. GPU gates cannot be evaluated here; they remain gated on a host with a
  supported NVIDIA device.
- **P4.5b (CPU thread/affinity sweep):** the documented i5-13600K P/E topology
  no longer exists. The current CPU is homogeneous Zen 2, so P/E tuning is
  inapplicable. A sweep on this host would measure new hardware, not the
  documented baseline.
- **ISA:** the current CPU exposes AVX/AVX2/BMI1/BMI2/F16C/FMA/SSE4.2/SSE4A
  (no AVX-VNNI, no AVX-512). The documented i5-13600K ISA list included
  AVX-VNNI, which this CPU lacks.

A refreshed hardware fingerprint for the current host is recorded at
`2026-12-16-p4-5b-hardware-fingerprint-swarmone.json` (schema-valid, canonical
digests recomputed). It is a state capture, not a calibration run.

## Host: Dell Precision T5500

- GPU1 (second V100) is occupied by another workload; the dual-V100 stress
  matrix remains gated (per P0.7/P2.x policy: one heavy GPU workload per
  physical host unless contention is explicitly measured).
- CPU-only profiles remain possible (P5.7).

## Action taken

- Recorded the state change above.
- Constructed a schema-valid refreshed hardware fingerprint for swarmone.
- Did **not** run a P4.5b calibration sweep: the documented baseline hardware
  (i5-13600K P/E topology) is gone, and running on the new CPU would produce
  results that do not correspond to any documented baseline. This is recorded
  as a deliberate deferral, not a silent skip.
