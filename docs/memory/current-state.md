# Current project state

**Snapshot date:** 2026-12-04  
**Working branch:** planning/inkling-cpu-quant-hybrid-autotune  
**Purpose:** compact resume context. See linked source documents for detail.

## 2026-12-04 P0 inventory update

- The active target branch is `planning/inkling-cpu-quant-hybrid-autotune`, based on PTX ancestry. See [P0 lineage and evidence](../history/2026-12-04-p0-source-hardware-model-baseline.md).
- Fedora i5-13600K supports the existing AVX2/FMA CPU path; RTX 5060 Ti builds but its runtime test is blocked while the GPU is busy and no project GPU lock is present.
- T5500 Xeon X5675 has SSE4.2 and no AVX, NASM is absent, and the two V100 devices identify as SXM2. Physical safety, NVML, and GGUF cross-reader gates remain unresolved.
- Exact Inkling model and Pi adapter metadata are pinned; local T5500 IQ3_XS GGUF publisher revision is unknown. No trained lookup table tensors were identified in its inventory.
- Codex CLI 0.149.0 exposed local skills in prompt input; root AGENTS.md was explicitly read because automatic injection was not shown by that check.
- P0.18 accepted the inventory with explicit target-specific blockers. Fedora AVX2 and T5500 SAFE_CPU Qwen3 baselines are recorded; Inkling-runtime and GPU gaps remain open.

## P0.11 CPU baseline follow-up

- A pinned Qwen3-0.6B Q8 fixture now has a Fedora AVX2 baseline and an actual T5500 X5675 SAFE_CPU baseline. CPU build/math, 16 server responses, four golden prompts, 27 KV snapshot checks, 470 loader-corruption cases and a one-chunk WikiText PPL check passed; three constrained decode smoke results were 25.90/38.60/36.85 tok/s and are noisy under host load. Evidence is linked from [the 2026-12-04 P0 report](../history/2026-12-04-p0-source-hardware-model-baseline.md) and [baseline knowledge](../knowledge/baselines.md).
- P0.11 remains blocked for complete target coverage: the optimized CPU binary requires AVX2/FMA/F16C, while SAFE_CPU has been measured on X5675 with Qwen3 only; no Inkling-compatible runnable artifact is staged; RTX runtime remains occupied/unlocked; physical T5500 V100 integration is unverified. No weights were copied into Git.
- The snapshot harness previously allowed missing models to become a silent 0/0 pass; it now fails on missing required fixtures, and regression requires a nonempty all-passing snapshot summary.
- P1.1–P1.4 and P1.7–P1.10 are complete: current optimized model inference requires AVX2/FMA3/F16C; startup rejects unsupported inference before optimized parsing/loading; the provisional i5 Q8 affinity/thread baseline is recorded; Q4_0 format rules, reference quantization and v3 metadata are implemented; and the standalone AVX2 Q4_0 matvec passes parity tests. v1/v2 and v3 Q8 synthetic models run; Q4_0 files round-trip metadata but remain rejected by model inference pending integration. Shared-host contention makes the CPU baseline unsuitable for choosing defaults. P1.6 dispatch coverage is in progress. P1.5a mapped the safe fallback boundary. P1.5b–P1.5d added scalar math, attention, selection, and Q8 paths and a compile-time SAFE_CPU inference binary. `make test-inference-safe` audits the complete executable for VEX/AVX and runs a deterministic one-layer synthetic Qwen3 forward pass against the Python reference (cosine 1.0, top1 match, max absolute difference 7.63e-6); the test uses four threads. Normal optimized inference remains unchanged. P1.5e adds a separate SAFE_CPU dispatch module that selects the scalar family on mocked X5675-class CPUID. The standard optimized binary still rejects X5675. Actual T5500 SAFE_CPU Qwen3 baseline is complete: 0.77/2.73/3.72/5.96 tok/s median at 1/4/6/12 threads, matching the same-commit Fedora greedy output hash and with one-prompt logits metrics preserved. This is fixed-token backend parity, not language-quality or Inkling validation. P1.6 dispatch tests pass on Fedora and actual X5675 rejection is captured. P1.11 scalar Q4_0 matvec parity now passes the no-AVX audit and independent oracle on Fedora and T5500; it remains standalone. P1.12a verifies mixed v3 Q4_0/Q8_0 exporter descriptors; P1.12b mixed Python reference loading and dense-oracle parity pass, including a real Qwen3 Q8 logit regression against saved T5500 output. P1.12c assembly descriptor validation now accepts valid Q4 metadata and rejects malformed metadata, while both optimized and SAFE_CPU executables still fail closed before inference. P1.12d1 Q4 threadpool parity and d2 descriptor lookup/format comparison pass. P1.12d3a routes v3 Q8 norms/projections through descriptors and splits potentially mixed groups; optimized and SAFE_CPU v2/v3 output regression passes. Q4 embedding/head integration and mixed forward validation remain, so Q4 inference is still fail-closed. Inkling, GPU, P0 safety and parser gaps remain gated. See [P1.5a audit](../history/2026-12-04-p1-5-safe-backend-audit.md), [P1.5e1 record](../history/2026-12-04-p1-5e1-safe-dispatch.md), [P1.5b1 work record](../history/2026-12-04-p1-5b1-scalar-math.md), [P1.5b2 work record](../history/2026-12-04-p1-5b2-transcendentals-rope.md), [P1.5b3 work record](../history/2026-12-04-p1-5b3-scalar-selection.md), [P1.5c work record](../history/2026-12-04-p1-5c-scalar-q8.md), [P1.9](../history/2026-12-04-p1-9-metadata-progress.md) and [P1.10](../history/2026-12-04-p1-10-q4-0-avx2-kernel.md).

## Repository

- Working repository: [aliasfoxkde/llm.asm](https://github.com/aliasfoxkde/llm.asm).
- Architectural upstream: [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm).
- PTX CUDA source fork: [ryasrk/llm.asm](https://github.com/ryasrk/llm.asm).
- Current lineage passes through the PTX fork. Adding a remote does not alter GitHub fork-parent metadata.
- Keep origin pointed to the user's fork. Pin source SHAs before porting. Do not migrate or rewrite repository history as part of P0.

## Target systems

| Host | User-provided inventory | Constraint |
|---|---|---|
| Fedora | Intel i5-13600K, RTX 5060 Ti 16GB, 32GB RAM | AVX2 CPU and CC12.0 GPU; verify runtime features |
| Dell T5500 | Intel Xeon X5675, 2× V100 16GB, 96GB RAM reported | SSE4.2-safe CPU, CC7.0 Volta; verify physical power/cooling, RAM and PCIe/P2P |
| Android feasibility target | 2025 Moto G Stylus 5G, Snapdragon 6 Gen 3 / SM6475-AB, Adreno 710, 8GB physical + 8GB virtual RAM reported | Feasibility target only; verify exact handset, CPU features, Vulkan, NDK, thermals and accelerator support |

These are user-provided targets until validated on-device/on-host. Virtual memory is not physical model-resident RAM.

## Technical direction

- Treat alesha-pro as architectural upstream and ryasrk as selected PTX source.
- Preserve existing RTX Q8/ternary path.
- Do not assume X5675 supports AVX2 or CC8+ PTX runs on V100.
- CPU may dispatch GPU work using a VRAM-resident expert; GPU performs the math. CPU execution requires host-accessible weights.
- Use canonical host-resident tables where practical, bounded pinned staging and per-GPU caches; benchmark mapped-host reads against batched transfers.
- Distinguish trained PLE/Engram tables, runtime prompt-lookup caches and DFlash2 state.
- Autotuning is staged, bounded, quality-gated, fingerprinted and reversible.
- Future ARM direction: architecture-neutral interfaces, Linux AArch64/NEON CPU backend, then optional Android Vulkan/QNN exploration. Do not make ARM/mobile a P0–P5 prerequisite.
- Phone-server stretch: small local models and lightweight tasks over an authenticated LAN API; explicit service lifecycle, thermal/power controls and physical RAM budget are mandatory.

## Documentation and AI workflow

- Root README is the concise entrypoint; [docs map](../README.md) is the full documentation map.
- [Task index](../TASKS.md), [feature matrix](../FEATURES.md), [agent instructions](../instructions/AGENT.md), [handoff template](../instructions/handoff-template.md) and [AI workflow](../instructions/AI-WORKFLOW.md) are canonical.
- Four repository skills are authored under [.agents/skills](../../.agents/skills/README.md); Codex CLI 0.149.0 exposed them and three applicable skills were read and used. Root `AGENTS.md` was explicitly read because auto-injection was not shown in the client diagnostic; see DOC.6–DOC.7 and the [P0 report](../history/2026-12-04-p0-source-hardware-model-baseline.md).
- Actual target tool availability is recorded in the [tools inventory](../tools/inventory.md) and P0 host manifests (DOC.8–DOC.9).
- DOC.1–DOC.11 are done; DOC.12 remains. P0 is accepted with explicit hardware safety, model runtime, tensor cross-reader and test coverage blockers. P1 is doing; P2–P5 remain gated; P6 is future/stretch.

## Immediate next actions

1. Implement and validate a safe scalar/SSE4.2-compatible Q8 backend; then resume P1.5 X5675 baseline and finish P1.6 fallback-selection coverage.
2. Keep P0 blockers visible; resolve T5500 physical/NVML, GPU-idle/lock, Inkling runtime and tensor cross-reader gaps when their prerequisites become available.
3. Do not begin kernel rewrites, Volta stress tests or hybrid scheduling before their prerequisites and safety gates pass.
4. Keep P6 deferred unless the core sequence is complete or the user explicitly reprioritizes it.
