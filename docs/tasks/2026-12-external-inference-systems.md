# Implementation tasks: external inference-system research

**Date:** 2026-12-10  
**Branch:** research/prefill-decode-state-architecture-2026-12  
**Research basis:** [research assessment](../research/2026-12-10-prefill-decode-state-infrastructure.md) and [architecture proposal](../architecture/phase-specialized-execution-and-state-abi.md).

## Execution order

This is a gated plan, not approval to implement every item at once. Start with contracts and cheap measurement. Keep the production path unchanged until each acceptance gate passes.

| ID | Priority | Task | Dependencies | Size | Status |
|---|---|---|---|---:|---|
| R16 | P0 | Versioned execution-state ABI and memory-lifetime contract | None | M | todo |
| R17 | P1 | Prefill/decode phase representation feasibility and baseline | R16 optional | S-M | todo |
| R18 | P1 | Blackwell NVFP4 PTX/JIT feasibility prototype | R17 | M | todo |
| R19 | P2 | ODP streamed-prefiller block pipeline | R17; qualified separate prefiller | L | blocked on evidence |
| R20 | P2 | Model-specific learned KV compaction | R16 | L | research |
| R21 | P3 | Pair-specific cross-model state bridge | R16; trained compatible bridge | L | research |
| R22 | P3 | Optional Linux NVIDIA-driver transport qualification | Independent; disposable host | M | research |
| R23 | P1 | Neural drafter adapter and batched target verification | Extends R8; Ember findings | M-L | todo |

## R16 — State ABI and memory planning

**Goal:** make sequence state, immutable snapshots, speculative state and memory ownership explicit before adding new state types.

Work:
- Define state header and component manifest described in the architecture proposal.
- Cover current dense KV snapshots first; add versioned component kinds for H/K/V/R/C/POS/AUX without pretending the current engine computes all of them.
- Add committed logical clock, tokenizer/template/model fingerprints, rotary policy, layout/codec IDs and checksums.
- Define mutable working state versus immutable snapshot/fork ownership.
- Define memory categories and peak-lifetime calculation for weights, sequence state, workspace, speculation and bounded host staging.

Acceptance:
- Host tests for header encode/decode, version rejection, shape/length overflow, checksums, model mismatch, tokenizer mismatch and manifest completeness.
- Existing snapshot round-trip remains token/logit identical.
- A failed load does not mutate active device state.
- Memory planner tests cover zero-slot, minimum-size, overflow and maximum-live-set cases.
- No runtime dependency or binary-size increase in the current fast path.

## R17 — Prefill/decode phase specialization feasibility

**Goal:** identify whether separate phase formats have material value for an actual llm.asm target.

Work:
- Establish interleaved baseline results for prompt lengths 128, 512, 2K, 4K, 8K, 16K and 32K where model context permits.
- Record prefill throughput, TTFT, decode throughput, peak VRAM, weight bytes, KV bytes and accuracy.
- Compare existing compact decode representation with a possible native-compute prefill representation.
- First test a shared logical checkpoint/format conversion. Avoid separate weights and QADD until shared-weight behavior is characterized.
- State explicit phase switching and checkpoint identity rules in the model manifest.

Acceptance:
- Reproducible end-to-end win greater than measurement noise on representative prompt lengths.
- No unexplained top-1 changes; run existing prefill KL/PPL suite for representation changes.
- No increase in decode weight residency unless an explicit separate-prefiller profile is enabled.
- Current path remains fallback with an observable reason.

## R18 — NVFP4 PTX/JIT feasibility

**Goal:** establish whether Blackwell SM120 can execute a useful native NVFP4 prefill path through this repository's CUDA Driver API + PTX architecture.

Work:
- Verify required PTX ISA, driver JIT, SM120 instruction forms, operand layouts, scale formats and accumulator behavior from primary NVIDIA documentation.
- Build a standalone PTX microkernel prototype outside production dispatch.
- Compare outputs to a high-precision reference and current prefill path.
- Benchmark matrix shapes representative of current models and candidate Qwen3-family models.
- Keep architecture gating and PTX module identity explicit.

Acceptance:
- PTX JIT success on target Blackwell hardware/driver without NVCC or CUDA Runtime dependency.
- Kernel correctness tests across aligned and tail dimensions.
- End-to-end prefill benefit after packing/dequantization/scale overhead is counted.
- KL/PPL and greedy-token results inside declared accuracy class.
- If PTX/JIT or end-to-end benefit fails, document blocker and stop; do not adopt Python/CUTLASS as an unplanned dependency.

## R19 — Offloaded disaggregated prefill (ODP)

**Goal:** determine whether an additional trained prefill checkpoint can improve quality/TTFT when its residency is too expensive.

Work:
- Gate on an identified model where a compact decode checkpoint shows meaningful accuracy loss and an independently trained prefiller shows a measurable quality gain.
- Prototype bounded NVMe → pinned host → GPU staging with at least two reusable slots and explicit completion events.
- Measure cold and warm page-cache paths, transfer floors, block sizes, read-ahead, overlap and short-prompt behavior.
- If borrowing memory from decode weights, prove exact restoration before decode and include overlap in the VRAM plan.

Acceptance:
- Cold-cache read/transfer floor and end-to-end TTFT measured for 128–32K prompts.
- Longer-prompt compute amortizes storage overhead on the target workload; short prompts have a clear opt-out.
- Decode begins only after every borrowed allocation and weight region is restored/validated.
- Bounded staging, no untracked mapped-host spill, no silent CPU fallback.

## R20 — Learned KV compaction

**Goal:** reduce physical attention-cache occupancy while preserving logical positions and exact non-attention state.

Work:
- Select one architecture/checkpoint and obtain or train a compatible selector; do not reuse another model's selector because dimensions match.
- Prototype a sparse retained-position map plus attention kernels that use original positions for RoPE and masking.
- Preserve sequence clock, retained anchors, recurrent state, convolution endpoints and any terminal hidden state required by the model.
- Implement immutable compacted snapshots and repeated compaction.
- Compare dense versus compacted continuation on needle retrieval, long-document QA, repository lookup, structured records, multi-turn/tool-output prompts and PPL/KL.

Acceptance:
- At least 4x and 8x retention profiles with bytes and memory peak reported.
- Correct absolute position and masking across chunked prefill, decode and restore.
- Exact recurrent/conv state preservation for hybrid models.
- Model-specific quality gates measured on held-out prompts; synthetic repeated-token tests are insufficient.
- Compaction never falls back to text summarization or prompt replay.

## R21 — Pair-specific cross-model state translation

**Goal:** transfer working memory from one model to a specifically trained/qualified target model without replaying historical prefix.

Work:
- Define a directional bridge manifest pinning exact source/target checkpoint revisions, tokenizer alignment, state layout, architecture pair, translation tensors and validation.
- Start only with an architecture-matched sibling pair and complete H/K/V/R/C state if those components exist.
- Reject sparse/compacted inputs until the bridge explicitly supports the source representation.
- Use immutable source tensors and target installation validation; expose target historical prefill tokens as zero only when they are actually zero.
- Evaluate teacher-forced continuation NLL, JS divergence, native context recovery, and free-generation quality/behavior.

Acceptance:
- Explicit incompatibility for wrong model hash/revision, tokenizer mismatch, layout mismatch, unsupported phase or missing state fields.
- Zero historical target-prefix replay in qualified path; question/suffix prefill is counted separately.
- Source state remains unchanged on failure.
- Free-generation and held-out task gates pass. Teacher-forced evidence alone does not qualify production.

## R22 — Optional nvdriver transport qualification

**Goal:** collect DMA/P2P/BAR1/driver transport evidence without introducing a kernel-driver dependency.

Work:
- Record stock-driver/kernel versions, GPU PCI IDs, BAR1 sizes, topology, P2P capability and errors.
- Baseline pinned H2D/D2H, peer copies where supported, CUDA graph replay, NVLink where present, and representative prefill/decode.
- Compare nvdriver only on an approved disposable host and with exact-device support documented.
- Keep driver install, P2P unlock or clock modification outside normal engine build/deployment.

Acceptance:
- Same hardware/workload under stock and experimental drivers; report exact driver and commit.
- No use on production desktop or burst server without explicit operator approval.
- Driver-specific code is not required by any llm.asm build, artifact, model loader or runtime path.
- No clock overdrive as part of this plan.

## R23 — Neural drafter adapter and batched verification

**Goal:** extend R8 from prompt lookup/ngram to optional DFlash2/MTP-style drafter backends.

Work:
- Define engine-independent drafter interface: candidate tokens, optional q distributions, draft length, hidden-state/tap inputs and drafter identity.
- Implement target batched verification with committed-prefix semantics and explicit speculative rollback.
- Add adaptive K with bounded min/max and warm-up; record acceptance distributions and draft/verify latency.
- Reuse target prefill taps only when target architecture exposes a compatible hidden-state boundary.
- Keep stochastic speculation separate from greedy exactness tests.

Acceptance:
- Greedy output bit/token-exact against non-speculative target on a broad fixed corpus.
- Rejection/partial acceptance/EOS/context-limit/cancellation paths pass state rollback tests.
- Stochastic path passes distributional/rejection-sampling tests, not only top-1 checks.
- End-to-end speedup includes drafter, hidden-state transfers and verifier cost.
- Model-specific DFlash2/MTP weights are never assumed present; unsupported model/config rejects cleanly.

## Implementation policy

- Research/docs first. No large model weights, prebuilt DLLs, copied third-party kernels or private artifacts in Git.
- New PTX kernels are tested with a numerical reference before host dispatch integration.
- Preserve current path behind explicit feature flags until new path passes correctness and end-to-end gates.
- Every claimed speedup reports model, quantization, GPU, driver, prompt/context, KV format, warm/cold cache and run statistics.
- No production driver swap, GPU overclock or default execution-path change in this research branch.
