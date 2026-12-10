# Agent handoff: phase-specific inference and model-state roadmap

**Branch:** research/prefill-decode-state-architecture-2026-12  
**Repository:** aliasfoxkde/llm.asm  
**Base:** main  
**Purpose:** turn the research on Ember Engine, Disaggregated Quantization, nvdriver and LatentPort into an implementable, test-gated roadmap.

## Mission

Implement the roadmap in small, reviewable phases without destabilizing the current NASM/PTX inference path. This branch is documentation-first; do not treat it as permission to copy third-party implementation source or replace the existing backend.

Read first:
1. [Engineering practices](../PRACTICES.md)
2. [Research assessment](../research/2026-12-10-prefill-decode-state-infrastructure.md)
3. [Architecture proposal](../architecture/phase-specialized-execution-and-state-abi.md)
4. [Task breakdown](../tasks/2026-12-external-inference-systems.md)
5. [Current roadmap](../ROADMAP.md)

## Mandatory constraints

- Preserve NASM host + CUDA Driver API + embedded PTX. No mandatory CUDA Runtime, NVCC, PyTorch, Triton, C++ server or Python inference dependency.
- Keep the current reference path buildable and available behind explicit feature flags.
- Do not copy source from Ember Engine or IST-DASLab/disaggregated-quantization: no root LICENSE was present in either inspected repository. Reimplement from public algorithm descriptions/specifications or obtain explicit permission.
- nvdriver is an independent kernel-driver project. Do not add it as a dependency, install it, replace the stock driver, overclock a GPU, or change a production machine.
- LatentPort selectors and bridges are model-specific trained artifacts. Do not load them for a different model or claim universal state portability.
- Preserve current numerical-quality gates. Quantization and sparse-KV experiments require full KL/PPL/retrieval evaluation.
- Do not commit model weights, generated binaries, downloaded artifacts, credentials, private prompts or benchmark cache files.

## Recommended work sequence

### Phase A — state and memory contracts (R16)

Create host-side deterministic schemas and tests before changing kernels:
- versioned state header and component manifest;
- exact model/tokenizer/template identity;
- logical token clock and absolute position policy;
- dense/sparse K/V metadata;
- optional H/K/V/R/C/AUX component kinds;
- immutable snapshot/fork ownership;
- committed versus speculative boundaries;
- bounded memory planner with explicit live-set accounting.

Start with the existing dense KV snapshot format. Do not pretend recurrent or convolution state exists in the current dense model path; schema should be extensible while only implemented component kinds are emitted.

### Phase B — measurements and phase-path feasibility (R17/R18)

Measure current model before designing a new format. Use interleaved A/B runs and existing single-GPU lock. Report prompt lengths, TTFT, prefill tok/s, decode tok/s, VRAM, KV bytes and quality.

Then create an isolated Blackwell NVFP4 PTX feasibility prototype:
- check PTX ISA and Driver JIT support against primary NVIDIA documentation;
- prove one small kernel first;
- test numerical output against a reference;
- measure packing/scale/launch overhead;
- stop if JIT path or end-to-end value is not demonstrated.

Do not port DQ's CUTLASS/PyTorch implementation wholesale.

### Phase C — optional streamed prefiller (R19)

Only proceed if a distinct prefill checkpoint is justified by measured quality and TTFT. Build a bounded asynchronous block loader with explicit slot ownership and read/transfer/compute overlap. Prove decode-weight restoration before decode. Include cold SSD latency; do not optimize only warm page-cache runs.

### Phase D — optional state compaction/bridge (R20/R21)

Start with exactly one model profile and one selector or bridge trained for that exact model/pair. Preserve original logical positions and complete hybrid recurrent/conv state. Reject unsupported formats rather than silently replaying or coercing them.

For state transfer, teacher-forced NLL/JS evidence is necessary but not sufficient: add free-generation, held-out retrieval and multi-turn tests.

### Phase E — speculation (R23 / existing R8)

Add a model-agnostic drafter interface and multi-token verifier. Start with prompt lookup/ngram. Neural DFlash2/MTP requires compatible target taps and trained draft weights. Verify committed state, partial acceptance and rollback before optimizing adaptive K.

## Per-phase deliverables

For each phase:
1. Update task status and progress log in docs/ROADMAP.md.
2. Add design notes for any changed ABI, layout or execution invariants.
3. Add host/reference tests before PTX kernels.
4. Keep a baseline feature flag and exact reproduction command.
5. Run relevant tests from docs/PRACTICES.md; include accuracy tests for numerical approximations.
6. Record failed attempts and measured no-gains.
7. Do not merge to main or change the default runtime path without explicit user review.

## Definition of done

A task is done only when its acceptance criteria in the task breakdown are met, the current default path remains intact, all required tests pass, docs reflect actual behavior, and benchmark claims can be reproduced from committed scripts/configurations. A design note or compile-only prototype is not a completed inference feature.
