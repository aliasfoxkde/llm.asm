# P3.5a — V100 read-only host-file mapping parity

**Date:** 2026-12-08 UTC
**Status:** bounded synthetic mapping/parity passed on the T5500 V100; other device coverage remains open.

Extended the CUDA Driver API test to register a read-only `MAP_PRIVATE` file mapping, obtain its device alias and launch a small sm_70 kernel that reads the mapped host bytes into device-local output. CPU and GPU bytes matched for the complete 4 KiB synthetic file. The region lifecycle recorded the mapped device pointer and prevented close until reference release and unmap.

Research found that V100 reports no host page-table access but does support read-only host registration. NVIDIA requires `CU_MEMHOSTREGISTER_READ_ONLY` for a CPU read-only mapping on such a device. Registration uses `DEVICEMAP | READ_ONLY` and a `CU_CTX_MAP_HOST` context. The first registration without READ_ONLY returned `CUDA_ERROR_INVALID_VALUE`; the capability-gated flag fixed that. The lifecycle test also found P3.2 had zero map slots, so `readonly_file_region` now owns fixed mapping metadata and must remain at a stable address while open. `ptxas` caught and helped correct invalid use of PTX special registers as arithmetic operands.

The test ran with the exact GPU1 UUID visible under `/home/mkinney/LLM/.gpu.lock`. GPU1 returned to 0 MiB / 1% / 42 C. No GPU0 access, timing, model table, sustained load or inference was involved.

## Validation

- `make test-readonly-file-region test-memory-region`: passed with baseline no-AVX audits; lifecycle test covers map/close refusal/unmap.
- CUDA test binary compiled with strict warnings and passed no-AVX audit.
- `/usr/local/cuda-12.9/bin/ptxas -arch=sm_70`: PTX validated; 8 registers, no spills.
- T5500 `--mapped-read`: 4,096 bytes read by the V100 kernel from a read-only mapped host file; exact CPU/GPU parity passed; mapping/unregistration cleanup passed.
- No performance benchmark.

See [NVIDIA flag/capability research](../research/2026-12-08-cuda-mapped-readonly-host-pages.md) and [raw validation evidence](evidence/2026-12-08-p3-5a-v100-host-mapping/validation.txt).
