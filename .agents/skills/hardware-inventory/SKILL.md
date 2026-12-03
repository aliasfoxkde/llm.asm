---
name: hardware-inventory
description: Use before implementing or benchmarking CPU, GPU, multi-GPU, memory-mapping, PCIe, or hardware-specific inference work.
---

# Hardware inventory

## Trigger
Use when discovering or validating a target workstation/server, runtime ISA, GPU support, memory capacity, PCIe topology or physical hardware constraints.

## Prerequisites
Read [P0 task list](../../../docs/tasks/phase-0-source-hardware-model-baseline.md), [hardware architecture](../../../docs/research/2026-12-03-heterogeneous-memory-residency.md), and [tool inventory](../../../docs/tools/inventory.md).

## Procedure
1. Confirm the named host and whether commands will execute on that host. Do not confuse the agent's local computer with the target system.
2. Discover installed tools and versions before depending on them.
3. Record OS, kernel, CPU model/stepping, sockets, core topology, ISA flags, allowed CPU set, RAM and NUMA.
4. Record each GPU model, board/SKU if available, PCI IDs, compute capability, VRAM, driver, temperature, clocks, power limit and PCI bus ID.
5. Record PCIe negotiated generation/width, BAR1, GPU-to-GPU peer capability and NVLink status where available.
6. Record storage and relevant host-memory constraints.
7. On T5500, validate card SKU/form factor, slot limits, auxiliary power, PSU, cables, airflow, cooling and chassis fit before stress tests.
8. Distinguish vendor-published specifications from values observed on the machine.
9. Save machine-readable output plus raw command output in an approved artifact location; redact private paths and identifiers where necessary.
10. Update the P0 checklist with evidence links and unresolved blockers.

## Candidate commands
Use only commands present on the target host; capture their versions:
`uname -a`, `cat /etc/os-release`, `lscpu`, `grep -m1 '^flags' /proc/cpuinfo`, `free -h`, `numactl --hardware`, `dmidecode -t memory`, `lspci -nn -vv`, `nvidia-smi -q`, `nvidia-smi topo -m`, `sensors`, `nasm -v`, `ld --version`.

## Outputs
A dated hardware manifest for each host, raw discovery outputs, a CPU/GPU compatibility table and an explicit pass/block decision for risky physical configurations.

## Verification
Repeat key discovery on the actual host and ensure manifest values agree. Do not infer AVX2, CC, P2P, NVLink or safe power configuration from a product-family name alone.

## Stop conditions
Stop before stress load when power/cooling compatibility is unresolved. Do not alter firmware, power cabling, PSU, cooling or hardware without explicit user approval.
