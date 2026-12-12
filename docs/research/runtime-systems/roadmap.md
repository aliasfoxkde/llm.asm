# Runtime systems research roadmap

**Status:** proposed sequence. Atomic task status lives in tasks/phase-rs-runtime-research.md.

| Order | Work | Dependency | Reason |
|---|---|---|---|
| P0 | RS0 source and ownership reconciliation | None | Protect active session/TriAttention/P7/P8 work. |
| P1 | RS1 baseline instrumentation and benchmark contract | RS0 | Measure bottlenecks before choosing kernels or allocators. |
| P2 | RS2 operation capability and fallback design | RS0, RS1 | Make hardware/model support explicit. |
| P3 | RS3 memory budget and contiguous VMM feasibility | RS1, RS2 | Candidate allocation improvement that preserves contiguous addressing. |
| P4 | RS4 session/engine/KV checkpoint integration | [PR #5](https://github.com/aliasfoxkde/llm.asm/pull/5) and P7/P8 ownership review | One authority for transcript and KV. |
| P5 | RS5 fixed-depth DFlash2 experiment | RS4 plus compatible target/draft | Measure net single-stream benefit with exact verification. |
| P6 | RS6 adaptive speculative scheduling | RS5 | A controller is meaningful only after fixed-depth data exists. |
| P7 | RS7 retention and sparse-attention evaluation | [PR #6](https://github.com/aliasfoxkde/llm.asm/pull/6) scorer parity plus RS1/RS2 | Evaluate selector policies with trustworthy scoring and workloads. |
| P8 | RS8 host staging, paging and MSA decision | RS1, RS3 | Add only when VRAM pressure justifies non-contiguous access. |
| P9 | RS9 Vulkan feasibility spike | RS1, RS2 and actual non-NVIDIA hardware | Keep optional and independent of CUDA runtime. |

## Delivery lanes

### A. Correctness and ownership
RS0 resolves the base and PR ownership. RS4 aligns the session prototype with the real Engine/serve contract. Session code remains separately reviewable before server integration.

### B. Observability and capability
RS1 defines structured traces and matched benchmarks. RS2 makes operation/architecture coverage explicit. Do not gate a model on “CUDA available” alone; verify every required operation and format.

### C. Memory and KV
RS3 evaluates contiguous CUDA VMM growth and rollback. RS7 validates TriAttention before runtime work and compares recent-window/delayed-pruning controls. RS8 compares paging, MSA and staging against exact recomputation and contiguous allocation.

### D. Speculation
RS5 validates one DFlash2 model/draft pair at fixed depth. RS6 introduces adaptive policy only after per-position acceptance and cost traces exist. Keep speculation disabled by default until matched agent runs show improvement without quality loss.

### E. Portability
RS9 is a limited optional Vulkan spike after an actual AMD/Intel/Android device becomes available. It must not change CUDA default behavior.

## Promotion rules

Promote research only when source revisions and hardware/model identity are pinned, compatibility checks are explicit, reference tests pass, A/B repeats, quality remains within acceptance, memory/synchronization/failure paths are tested, and support/roadmap claims link to evidence.

## Branch relationship

- This branch is based on planning/inkling-cpu-quant-hybrid-autotune at the commit in source-lock.json.
- [PR #5](https://github.com/aliasfoxkde/llm.asm/pull/5) (single-agent session) and [PR #6](https://github.com/aliasfoxkde/llm.asm/pull/6) (TriAttention) remain separate drafts. Do not merge their branches into this research branch or duplicate their implementation.
- PR #5 SA7/SA8 and P7/P8 ownership must be reconciled before scripts/server.py or production NASM is touched.
- PR #6 must complete scorer parity and calibration before TriAttention integration.
- Existing DFlash2/adapter/Engram research is reference material; this pack does not recreate those reports.
- The post-P1 runtime/quality plan owns P7 model runtime and P8 general CI implementation. Link to those tasks rather than create a parallel code path.
