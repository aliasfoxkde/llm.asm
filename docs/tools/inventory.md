# Tool capability inventory

**Status:** candidate inventory. A command listed here is not confirmed installed on either machine. Update the status, exact version and tested host after runtime discovery.

## Repository and source control

| Capability | Candidate tools | Notes / observed use |
|---|---|---|
| Local Git | git | Not executed in the 2026-12-03 documentation session; validate on each target environment |
| GitHub repository operations | GitHub CLI/API or connected GitHub integration | **Session-observed 2026-12-03:** repository file read/write, branch search, commit inspection and branch comparison were available and successful for aliasfoxkde/llm.asm. This is not proof that a local CLI is installed or that another agent client has the same integration. |
| Source inspection | rg, grep, find, sed, awk, file, objdump, readelf | Candidate list; target-host availability unverified |
| Patch validation | git diff --check, compiler/linker | Candidate list; target-host availability unverified |

## CPU / operating system

| Capability | Candidate tools | Notes |
|---|---|---|
| CPU and ISA | lscpu, cpuid, /proc/cpuinfo | distinguish CPU flags from OS-enabled vector state |
| NUMA/topology | numactl, lstopo, hwloc | optional; record not installed if absent |
| Firmware/DIMM | dmidecode, BIOS/UEFI setup | dmidecode may require privileged access |
| OS and kernel | uname, /etc/os-release | capture version and architecture |
| CPU frequency/thermal | turbostat, sensors, cpupower | record permissions and limitations |

## NVIDIA / GPU / interconnect

| Capability | Candidate tools | Notes |
|---|---|---|
| Driver and GPU inventory | nvidia-smi | query model, UUID, CC if available, VRAM, driver, clocks, power and temperature |
| GPU topology | nvidia-smi topo -m, nvidia-smi -q | peer paths, NVLink, PCIe and BAR1 information |
| PCI inventory | lspci -nn -vv | negotiated link speed/width, device IDs and slot |
| CUDA Driver API probe | small project utility / libcuda query | do not require CUDA toolkit if driver API is the chosen architecture |
| Kernel profiling | Nsight Systems/Compute where compatible, project timers | verify exact GPU and driver compatibility |

## Build, test and measurement

| Capability | Candidate tools | Notes |
|---|---|---|
| Assembly/link | nasm, ld, objcopy, make | pin versions and flags |
| Reference/testing | Python 3, NumPy, project scripts | preserve venv and dependency versions |
| Performance | project benchmark scripts, perf, time | raw samples and variance |
| Memory/page cache | /proc, smaps, vmstat, perf stat | distinguish mmap bytes from resident bytes |
| Storage | fio or controlled file reads | only when storage performance is relevant |

## Inventory states

Use one of: available, missing, permission-limited, incompatible, not-needed, unknown.

For each actual tool record:
- exact command or API/action;
- binary/library/version;
- target host and date;
- whether privileged access is required;
- test result / exit status;
- limitation or fallback.

Do not run firmware, power-control, destructive disk, filesystem, or hardware stress commands as part of passive inventory. Obtain approval for privileged or physically consequential actions. See [AI workflow](../instructions/AI-WORKFLOW.md).

## Runtime observations

| Host | Observed capabilities and limits | Evidence |
|---|---|---|
| Fedora | `git`, `rg`, GCC 16.2.1, NASM 3.02, ld 2.46.1, make 4.4.1, Python 3.14.8, NumPy 2.4.6, tokenizers 0.23.2, `lspci`, `nvidia-smi` and CUDA Driver API available. `numactl` missing. `dmidecode` present but DMI reads denied. GPU telemetry works except `nvidia-smi -q -d PCI` selector is rejected; PCIe/BAR1 obtained with other query forms. | [Fedora manifest](../history/evidence/2026-12-04-fedora-manifest.json), [raw capture](../history/evidence/2026-12-04-fedora-p0-discovery.txt), [PCIe/BAR1](../history/evidence/2026-12-04-fedora-p0-pcie-memory.txt) |
| T5500 (initial 2026-12-04 inventory; rechecked 2026-12-08) | GCC 13.3.0, ld 2.42, make 4.3, Python 3.12.3, numactl 2.0.18, `lspci`, Python gguf 0.19.0 and CUDA Driver API available. NASM and `rg` (ripgrep) missing; use `grep`/`sed` for remote text searches. Initial NVML 580.196.07 / module 580.178.04 mismatch was superseded by a 2026-12-04 passive refresh where both reported 580.196.07 and `nvidia-smi` telemetry worked; BAR1 use, PHB topology and inactive NVLinks were observed. `dmidecode` present but firmware access denied. Installed llama.cpp model loader still cannot load `inkling2_loop`; its generic ggml C GGUF API successfully cross-checked all 724 tensors. A 2026-12-08 check found upstream llama.cpp 1.1.0-dev at commit `72a780e`; even `llama-bench --version` initializes CUDA and enumerates both devices when `CUDA_VISIBLE_DEVICES` is unset. Set it to the exact target UUID for GPU1 commands, or empty for CPU-only commands. | [T5500 manifest](../history/evidence/2026-12-04-t5500-manifest.json), [topology refresh](../history/evidence/2026-12-04-t5500-p0-topology-refresh.txt), [GGUF cross-check](../history/evidence/2026-12-04-p0-13-gguf-crosscheck-summary.txt), [parser check](../history/evidence/2026-12-04-t5500-llama-cpu-parser-check.txt), [device-enumeration observation](../history/2026-12-08-t5500-llama-device-enumeration.md) |

| Codex worker container `SWARMONE` (2026-12-08; not either target baseline) | Debian 13.7, kernel 6.12.107, AMD Ryzen 7 5700U (8 cores / 16 threads, AVX2), NASM 2.16.03, GCC 14.2.0, make 4.4.1, Python 3.13.5, Git 2.47.3, `rg` available. `nvidia-smi` and `libcuda.so.1` are unavailable; local CUDA link/runtime tests must use a CUDA-equipped host. CPU and OS builds/tests passed in this environment. | [2026-12-08 GPU route audit follow-up](../history/2026-12-08-ai-work-gpu-route-audit-followup.md) |
