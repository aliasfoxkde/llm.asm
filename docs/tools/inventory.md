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

## Runtime observations (2026-12-04)

| Host | Observed capabilities and limits | Evidence |
|---|---|---|
| Fedora | `git`, `rg`, GCC 16.2.1, NASM 3.02, ld 2.46.1, make 4.4.1, Python 3.14.8, NumPy 2.4.6, tokenizers 0.23.2, `lspci`, `nvidia-smi` and CUDA Driver API available. `numactl` missing. `dmidecode` present but DMI reads denied. GPU telemetry works except `nvidia-smi -q -d PCI` selector is rejected; PCIe/BAR1 obtained with other query forms. | [Fedora manifest](../history/evidence/2026-12-04-fedora-manifest.json), [raw capture](../history/evidence/2026-12-04-fedora-p0-discovery.txt), [PCIe/BAR1](../history/evidence/2026-12-04-fedora-p0-pcie-memory.txt) |
| T5500 | GCC 13.3.0, ld 2.42, make 4.3, Python 3.12.3, numactl 2.0.18, `lspci`, Python gguf 0.19.0 and CUDA Driver API available. NASM missing. `nvidia-smi` incompatible due NVML 580.196.07 vs loaded driver module 580.178.04. `dmidecode` present but firmware access denied. Installed llama.cpp 0.4.1-dev cannot load `inkling2_loop`. | [T5500 manifest](../history/evidence/2026-12-04-t5500-manifest.json), [raw capture](../history/evidence/2026-12-04-t5500-p0-discovery.txt), [parser check](../history/evidence/2026-12-04-t5500-llama-cpu-parser-check.txt) |
