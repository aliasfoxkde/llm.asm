# GPU route audit: selected-device visibility and architecture guard

**Date:** 2026-12-08 UTC.
**Commit:** `b7b1b7a`.
**Disposition:** CC7.0 rejection validated on physical GPU1; no project kernel or context was loaded.

## Findings

- The existing PTX module declares `.version 8.0` and `.target sm_80`; V100 is CC7.0. Changing a device ordinal cannot make the module compatible.
- The host selected CUDA-visible ordinal 0 but previously attempted context retention and module load without checking capability. The host now queries `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR/MINOR` through `cuDeviceGetAttribute` immediately after device selection and rejects major versions below 8 before retaining a primary context or loading the PTX module.
- NVIDIA documents that `CUDA_VISIBLE_DEVICES` controls which devices are visible and their enumeration order. A Driver API query with `CUDA_VISIBLE_DEVICES=1` mapped visible ordinal 0 to physical GPU1 at PCI `0000:04:00.0`, CC7.0.
- An isolated harness called the production `gpu_init` with shape-valid metadata. It returned the intended error: `unsupported GPU capability: this PTX module requires CC 8.0+; selected device reports CC 7.0`, with exit status 1. The guard exits before context/module initialization. GPU1 stayed at 0 MiB/0%; GPU0 remained at its existing user-service allocation and was not touched.
- `make gpu` assembled all host objects but could not link in this local environment because `/usr/lib/wsl/lib/libcuda.so.1` is unavailable. The host object linked against T5500's installed driver library for the isolated guard execution. This was not a project model run.

## Hardware and scope

The user has authorized bounded GPU1 use under the configured 150 W setting and attested adequate cooling. The existing evidence contains one instantaneous 188 W `dmon` sample while `nvidia-smi` reported a configured 150 W limit. The cap behavior and physical PSU/carrier/cabling remain unresolved; this audit therefore does not claim P0.7 complete. Keep future T5500 GPU work bounded to a single GPU, do not raise the limit or load GPU0, and do not conduct sustained stress or dual-GPU work until the physical/power record is reconciled.

No Volta kernel path was implemented. V100 support requires a separate CC7.0 module and tests that avoid CC7.5+ `ldmatrix`/integer-MMA and CC8.0+ FP16 MMA instructions currently present in this module. Qwen4 still has no `llm.asm` loader/runtime path; existing Qwen4 GPU results are upstream llama.cpp references.

## Validation and evidence

- NASM assembled `shared/gpu.asm` for the GPU build; object imports include both `cuDeviceGet` and `cuDeviceGetAttribute`.
- Object disassembly places both attribute queries and the CC<8 branch before primary-context flags/retention and `cuModuleLoadData`.
- Physical-device selection and guard behavior passed on T5500 GPU1 using `CUDA_VISIBLE_DEVICES=1`; exact output and after-state are in [guard evidence](evidence/2026-12-08-p2-1-v100-guard/).
- `make docs-check` passed (6 checker tests); `git diff --check` passed before commit.

## Primary references

- NVIDIA [CUDA environment variables](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html) — visible-device filtering and enumeration order.
- NVIDIA [CUDA Driver API device management](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__DEVICE.html) — `cuDeviceGet` and `cuDeviceGetAttribute`.
- NVIDIA [Volta compatibility guide](https://docs.nvidia.com/cuda/volta-compatibility-guide/) — architecture-specific code compatibility.
- NVIDIA [V100 datasheet](https://images.nvidia.com/content/technologies/volta/pdf/tesla-volta-v100-datasheet-letter-fnl-web.pdf) — 300 W SXM2 maximum and passive thermal solution.
- Repository [PTX capability matrix](../knowledge/gpu-kernel-capability.md) and [P0.7 hardware assessment](../research/2026-12-04-t5500-v100-sxm2-safety.md).
