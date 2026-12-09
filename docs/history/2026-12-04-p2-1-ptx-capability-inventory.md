# P2.1 PTX capability inventory

- **Date:** 2026-12-04
- **Task IDs:** P2.1 complete; P2.2 next; P2.3–P2.13 blocked or gated as listed in the Phase 2 checklist
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `17d1641`
- **End commit:** `9b59c0e`
- **Agent/runtime:** Codex; exact runtime build unknown
- **Skills:** `.agents/skills/task-execution/SKILL.md`, `.agents/skills/docs-maintenance/SKILL.md`, `.agents/skills/hardware-inventory/SKILL.md`; read and applied. No benchmark was run.
- **Tools:** `rg`, `sed`, Python 3 static PTX scanner, Git; official NVIDIA PTX ISA, CUDA 12.0 release notes, CUDA Driver API and CUDA Programming Guide references.
- **Scope:** Map all current PTX entries, host dispatch names, instruction families, minimum compute capability and documented driver baseline. Source-only; no GPU load.

## Findings

- `shared/kernels.ptx` declares PTX ISA 8.0 and target `sm_80`; the ternary include is concatenated into that module. All normal entries therefore have an effective CC 8.0 floor, regardless of lower instruction-specific floors.
- Static scan found 30 entries, of which 27 are host-dispatched. Three included entries (`matmul_t2q`, `attn_prefill_tc`, `attn_prefill_tc8`) have no host function-table entry.
- The normal PTX JIT baseline is CUDA 12.0 / Linux driver R525.60.13 per NVIDIA's PTX and CUDA release notes. This lower bound is documented, not tested on the minimum driver.
- PDL is a distinct CC 9.0+ path: its build changes the target to `sm_90`, emits `griddepcontrol`, and uses the Driver API extended launch path.
- Fedora RTX 5060 Ti CC12/driver615 is statically compatible, but runtime remains blocked by utilization and missing project lock. T5500 V100 CC7 is statically incompatible with the normal module, independently of P0.7's unresolved physical safety. A separate CC7.0 path is required.
- The current host selects device ordinal 0 and does not preflight compute capability before `cuModuleLoadData`; P2.2 covers diagnostics.

## Artifacts and validation

- [Capability matrix](../knowledge/gpu-kernel-capability.md)
- [Machine-readable static scan](evidence/2026-12-04-p2-1-ptx-capability-scan.json)
- [Scanner source](../../scripts/scan_ptx_capabilities.py)
- `python3 scripts/scan_ptx_capabilities.py` reported PTX 8.0 / `sm_80`, 30 unique entries, all 27 host names resolved, and three unbound entries.
- `python3 -m py_compile scripts/scan_ptx_capabilities.py` passed.
- Scanner SHA-256: `f1c1c9bc139ab07ab6c3ca5d7b6ee173895714eacd8ba947600e216f1b8dcd9e`.
- Main PTX SHA-256: `5366e7f45e3ce5ec02e846fa13a94739483bc8ef4ecc2fa65471cb91c9f0b933`.
- Ternary PTX include SHA-256: `f73dc4b9023a04149da1945eeffbea1b874e31a9607b62aa022374ce730641d0`.
- Official references: [PTX ISA 8.0](https://docs.nvidia.com/cuda/archive/12.0.0/parallel-thread-execution/index.html), [CUDA 12.0 driver minimum](https://docs.nvidia.com/cuda/archive/12.0.0/cuda-toolkit-release-notes/index.html), [PTX forward compatibility](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html#ptx-compatibility), [`dp4a`, MMA, `ldmatrix` and `griddepcontrol` target requirements](https://docs.nvidia.com/cuda/parallel-thread-execution/).

## Limitations

No CUDA context, PTX module JIT, kernel launch, profiler, or performance test was run. The driver floor is from NVIDIA documentation and has not been exercised. The static result does not validate any model's numerical behavior.

## Next atomic task

P2.2 — complete. Next is P2.3, blocked until the RTX is idle and available under the repository GPU lock. Keep V100 load tests gated by P0.7 and a separate CC7.0 path.
