# AI-assisted work record — P3.5a V100 host mapping

- **Date:** 2026-12-08 UTC
- **Task IDs:** P3.5a; overall P3.5 remains partial.
- **Start commit:** `041acf1`
- **Scope:** establish direct read-only host-file mapping and CPU/GPU byte parity on one bounded T5500 GPU1 route.
- **Repository skills applied:** `task-execution`, `docs-maintenance`, `hardware-inventory`, `benchmarking` (files read from `.agents/skills/`).
- **Research:** official NVIDIA CUDA Driver API type/memory references and CUDA Programming Guide; research note records flag values and device capability behavior. `ptxas` on T5500 verified the sm_70 kernel.
- **Implementation:** added stable per-file mapping slots to `readonly_file_region`, capability-gated read-only registration, and `--mapped-read` mode to the bounded Driver API test.
- **Validation:** host lifecycle tests, strict compile, no-AVX audits, exact 4 KiB CPU/GPU parity, synchronized cleanup and T5500 GPU1 before/after state. No benchmark.
- **Hardware impact:** exact UUID `GPU-027a17b6-6c89-5218-6011-b90f4980362d`, exclusive `/home/mkinney/LLM/.gpu.lock`, one tiny kernel; GPU0 remained hidden. GPU1 after state: 0 MiB, 1%, 42 C.
- **Boundary:** synthetic file only; no 40.96 GB table mapping, performance claim, model runtime integration or RTX validation. P3.5b remains gated by P0.10.
- **Evidence:** [P3.5a transcript](evidence/2026-12-08-p3-5a-v100-host-mapping/validation.txt) and [research note](../research/2026-12-08-cuda-mapped-readonly-host-pages.md).
- **End commit:** recorded after commit.
