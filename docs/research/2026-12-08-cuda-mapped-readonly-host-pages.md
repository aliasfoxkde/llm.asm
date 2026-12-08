# CUDA mapping of read-only host-file pages

**Date:** 2026-12-08 UTC
**Status:** source-verified and bounded parity-tested on T5500 V100 GPU1; other devices remain unverified.

## Finding

The T5500 V100 reports `CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES=0` and `CU_DEVICE_ATTRIBUTE_READ_ONLY_HOST_REGISTER_SUPPORTED=1`. NVIDIA documents that when host page tables are not used, read-only CPU-mapped memory must be registered with `CU_MEMHOSTREGISTER_READ_ONLY`; the device support is queryable through the latter attribute. The tested registration flags are therefore `CU_MEMHOSTREGISTER_DEVICEMAP | CU_MEMHOSTREGISTER_READ_ONLY` (`0x0a`). The CUDA context is created with `CU_CTX_MAP_HOST` before registration.

The first attempt used only `DEVICEMAP` and failed with `CUDA_ERROR_INVALID_VALUE` on the `PROT_READ | MAP_PRIVATE` mapping. Adding the capability-gated read-only flag fixed registration. The next attempt then exposed that `readonly_file_region` had no device-mapping metadata capacity; the descriptor now owns eight mapping slots tied to its stable address, and close refuses while a device mapping is recorded. Finally, `ptxas` caught that PTX special registers cannot be direct `mad.lo` operands; copying `%ctaid.x` and `%ntid.x` into registers fixed the kernel.

## Verified behavior

A UUID-filtered test on the T5500 registered one synthetic 4 KiB read-only file mapping, obtained the device alias, recorded the mapping in the region lifecycle, and launched a small sm_70 PTX byte-copy kernel that read all 4 KiB from host-mapped pages into GPU-local memory. A synchronous device-to-host copy matched every source byte. The test synchronized, released the region reference, unloaded the module, unregistered host memory, removed the region mapping record, and closed/unmapped the file.

The test ran under exclusive `/home/mkinney/LLM/.gpu.lock` with only GPU1 UUID `GPU-027a17b6-6c89-5218-6011-b90f4980362d` visible. GPU1 returned to 0 MiB, 1% utilization, 42 C. No GPU0 access, throughput timing, model table access, or Qwen4 inference was involved.

## Implications and boundaries

- Feature-detect read-only host registration instead of assuming flags work on every architecture/driver.
- Track the device alias in the region lifecycle and retain the mapping until kernels release their references.
- For V100, read-only mmap pages can be accessed directly by a kernel with the required read-only flag.
- This proves correctness for a synthetic 4 KiB mapping on one V100. It does not establish multi-device parity, table-scale performance, or superiority over gather plus pinned staging.
- RTX validation remains behind P0.10; sustained and dual-GPU testing remains behind P0.7.

## Primary references

- NVIDIA [CUDA Driver API type and flag reference](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html) — `CU_MEMHOSTREGISTER_DEVICEMAP`, `CU_MEMHOSTREGISTER_READ_ONLY`, and the device attribute governing read-only registration.
- NVIDIA [CUDA Driver API memory management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html) — `cuMemHostRegister`, `cuMemHostGetDevicePointer`, `cuMemHostUnregister` behavior and limits.
- NVIDIA [CUDA Programming Guide: page-locked and mapped memory](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/understanding-memory.html) — mapped host access traverses the CPU/GPU interconnect and has higher latency/lower bandwidth than device memory.
- [P3.5 task status and evidence](../tasks/phase-3-shared-memory-expert-residency.md).
