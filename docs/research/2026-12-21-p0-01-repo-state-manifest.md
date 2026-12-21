# P0-01: Capture git status, branch, HEAD, remotes and upstream refs

**Completed:** 2026-12-21
**Task:** P0-01 from Phase P0 (Source, hardware, model and baseline inventory)
**Prerequisite:** None

## Objective

Capture `git status`, branch, HEAD, remotes and upstream refs to create a saved repo-state manifest.

## Repository state

**Branch:** stable
**HEAD:** b5e91e27
**Status:** Clean working tree

## Remotes

**origin:** https://github.com/aliasfoxkde/llm.asm.git (fetch/push)
**ptx:** https://github.com/ryasr/llm.asm.git (fetch/push)
**upstream:** https://github.com/alesha-pro/llm.asm.git (fetch)

## Branch topology

**Local branches:**
- main
- planning/inkling-cpu-quant-hybrid-autotune
- planning/single-agent-session-optimization-2026-12
- planning/upstream-lineage-sass-portability-2026-12
- stable/2026-12-consolidation (current: stable)

**Remote branches (origin):**
- main
- planning/benchmark-platform-webapp-crossplatform-2026-12
- planning/inkling-cpu-quant-hybrid-autotune
- planning/inkling-dflash2-rtx5060ti
- planning/post-p1-runtime-integration-quality-2026-12
- planning/qwen4-lfm25-engram-platform-2026-12
- planning/single-agent-session-optimization-2026-12
- planning/upstream-lineage-sass-portability-2026-12
- research/adapter-aligned-speculation-engram
- research/runtime-systems-vulkan-arxiv-2026-12
- research/triatention-kv-compression-2026-12

**Remote branches (ptx):**
- harness
- main

**Remote branches (upstream):**
- main
- alesha-pro/baremetal-os-v1
- alesha-pro/spec-sass

## Recent commits

```
b5e91e27 feat(lt-01): pin LiteRT/LiteRT-LM commits, release versions, model bundle and license requirements
937d44be feat(w-01): complete prior-art/novelty matrix for single-stream inference scheduling
ce2d7cb3 feat(c-01): audit Coconut, CoLaR, Latent Thought Flow, SPOT and DLR papers/code/artifacts
2a65860e feat(a-02): audit OpenCodifier rules, deterministic operations and false-positive behavior
e282c04d feat(e-01): audit VIVERE current extraction schema and pipeline
5babc3a3 feat(i-01): audit public Qwen4 looped checkpoints
b092c578 docs(q-01-06): summarize Qwen4 architecture mapping
48765ede feat(q-06): map Engram/PLE hash/index, projections, gates and lookup semantics
1cec485c feat(q-05): map MoE router/top-k/shared expert behavior
91ffd3aa feat(q-03): map Gated DeltaNet state and reference forward path
8dbba260 docs(history): add upstream audit findings and branch topology analysis
34bbce6b feat(q-02): extract Qwen4 tensor inventory
```

## Upstream refs

**Upstream repository:** https://github.com/alesha-pro/llm.asm
**Upstream main:** Tracked, not merged
**Upstream branches:**
- alesha-pro/baremetal-os-v1
- alesha-pro/spec-sass

## Evidence

- Git status: clean working tree
- Git branch: stable
- Git HEAD: b5e91e27
- Git remotes: origin, ptx, upstream
- Git log: 12 recent commits shown above

## Limitations

- **No hardware manifest:** This task captures repository state, not hardware topology
- **No model inventory:** This task captures repository state, not model formats or quantization
- **No test inventory:** This task captures repository state, not test coverage

## Next task

P0-02: Map CLI -> server -> engine protocol -> model loader -> forward -> KV/state -> sampler -> output (requires P0-01)
