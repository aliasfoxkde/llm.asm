# Tool capability inventory

**Status:** candidate inventory. A command listed here is not confirmed installed on either machine. Update the status, exact version and tested host after runtime discovery.

## Repository and source control

| Capability | Candidate tools | Record |
|---|---|---|
| Local Git | git | version, remotes, branches, status, commit SHA |
| GitHub repository operations | GitHub CLI/API or connected GitHub tool | authorization, repository, action, resulting URL/SHA |
| Source inspection | rg, grep, find, sed, awk, file, objdump, readelf | version, command, artifact |
| Patch validation | git diff --check, compiler/linker | exact command and exit code |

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

Use one of: `available`, `missing`, `permission-limited`, `incompatible`, `not-needed`, `unknown`.

For each actual tool record:
- exact command or API/action;
- binary/library/version;
- target host and date;
- whether privileged access is required;
- test result / exit status;
- limitation or fallback.

Do not run firmware, power-control, destructive disk, filesystem, or hardware stress commands as part of passive inventory. Obtain approval for privileged or physically consequential actions. See [AI workflow](../instructions/AI-WORKFLOW.md).
