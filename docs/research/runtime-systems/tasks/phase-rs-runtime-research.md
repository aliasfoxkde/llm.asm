# RS — runtime systems research and integration tasks

**Status:** proposed  
**Branch:** research/runtime-systems-vulkan-arxiv-2026-12  
**Base:** planning/inkling-cpu-quant-hybrid-autotune at f7e0257800df47a6f43b1a7cf95e103cb0179664  
**Scope:** research, design and isolated proof-of-concept only. Production changes require task-specific approval.

## RS0 — Source, branch and ownership reconciliation

- [ ] **RS0.1 — Refresh revisions.** Re-read active inference branch, PR #5 session, PR #6 TriAttention, P7/P8 plan and DFlash2/adapter research. **Acceptance:** update source lock and comparison table; identify stale base commits.
- [ ] **RS0.2 — Resolve file ownership.** Produce owner-approved map for scripts/server.py, serve.asm, main.asm, gpu.asm, shared/**, session modules, P3/P7/P8 and docs. **Acceptance:** no concurrent write ownership without integration agreement.
- [ ] **RS0.3 — Review session integration.** Review SA1–SA6 implementation and tests; identify minimal real-engine adapter boundary. **Acceptance:** no duplicate model/KV owner.

## RS1 — Baseline and diagnostics

- [ ] **RS1.1 — Define versioned runtime trace schema.** Include build/model/tokenizer/device identity, render/tokenize/IPC, queue, prefix hit, prefill/decode, KV/memory and errors. **Acceptance:** JSON Schema and fixtures; no prompt/tool payload leakage.
- [ ] **RS1.2 — Capture target-only baseline.** One engine, one session, fixed model and workloads. **Acceptance:** raw manifests and matched repeats for short prompt, long prompt, continuation, tool batch and long decode.
- [ ] **RS1.3 — Split end-to-end costs.** Measure rendering, tokenization, request serialization, token-ID payload/parse, LCP, prefill, decode, sampling and queue wait. **Acceptance:** measured bottleneck attribution, no inferred wins.
- [ ] **RS1.4 — Define quality suite.** Reasoning, long-context retrieval, code tasks, tool cycles and task success. **Acceptance:** fixed prompts/seeds/tool outcomes and report format.

## RS2 — Operation capability and fallback

- [ ] **RS2.1 — Inventory executed operators/layouts.** Map current Qwen3 and planned models to host/GPU ops, shapes, dtypes, KV formats and PTX features. **Acceptance:** table cross-checked against code and tests.
- [ ] **RS2.2 — Specify capability record.** Include op ID, geometry, dtype/quant, CC/PTX constraints, workspace, numerical class, sync assumptions and fallback. **Acceptance:** schema plus positive/negative/partial fixtures.
- [ ] **RS2.3 — Specify explainable routing.** Build/load-time selection with stable reason codes and deterministic fallback. **Acceptance:** trace records chosen route and rejected alternatives.
- [ ] **RS2.4 — Validate architecture matrix.** Keep CC7 Volta and CC8+ routes separate; PTX JIT is not a compatibility bridge for absent hardware instructions. **Acceptance:** operator tests for each claimed model/device route.

## RS3 — Memory planning and contiguous CUDA VMM

- [ ] **RS3.1 — Produce allocation inventory.** Weights, KV, scratch, activations, staging, sampler, session and future draft buffers with lifetime/peak. **Acceptance:** estimates reconcile with measured allocation sizes.
- [ ] **RS3.2 — Design memory budget.** Hard limit, reserve, growth granule, alignment, OOM policy, teardown and telemetry. **Acceptance:** deterministic plan fails before partial initialization.
- [ ] **RS3.3 — Isolated VMM prototype.** Reserve contiguous VA and map/unmap physical backing with CUDA Driver API. **Acceptance:** grow/shrink, alignment, bounds, async safety, OOM rollback, leak and teardown tests on approved GPU.
- [ ] **RS3.4 — Compare allocator strategies.** Fixed allocation vs contiguous VMM vs minimal page-table prototype. **Acceptance:** latency, fragmentation, memory and complexity comparison; no production change without repeated win.

## RS4 — Session, KV lineage and checkpoint

- [ ] **RS4.1 — Reconcile session branch with current base.** Review SA1–SA6 and integrate only via reviewed commits. **Acceptance:** no rollback of active P7/P8/runtime work.
- [ ] **RS4.2 — Validate real EngineAdapter.** Exercise persistent engine with CPU fixture first. **Acceptance:** committed token/KV boundary, restart, reset, save/load and generation failure are proven.
- [ ] **RS4.3 — Version session/KV manifest.** Bind revision, event head, token ledger, model/tokenizer/template/tools, engine build, KV format and snapshot checksum. **Acceptance:** mismatch cold-starts safely.
- [ ] **RS4.4 — Define logical KV/position contract.** Separate absolute model position, logical entry, compact slot and physical residency. **Acceptance:** dense Qwen3 behavior unchanged; sparse lineage round trips correctly.
- [ ] **RS4.5 — Agent workflow test.** Sequential tool-using trace. **Acceptance:** deterministic order, one continuation per complete tool batch, no duplicate commit, exact checkpoint continuation.

## RS5 — Fixed-depth DFlash2 proof

- [ ] **RS5.1 — Lock target/draft compatibility.** Pin target, draft, tokenizer, adapter stack, quantization and checkpoint configuration. **Acceptance:** feature-tap and vocabulary compatibility report.
- [ ] **RS5.2 — Build target feature oracle.** Capture required target hidden states without changing target output. **Acceptance:** parity and stable layer/normalization identity against trusted reference.
- [ ] **RS5.3 — Prototype DFlash2 off production path.** Evaluate one compatible checkpoint and local-convolution/selector semantics. **Acceptance:** candidate IDs/scores match trusted reference; full vocabulary contract verified.
- [ ] **RS5.4 — Exact verify and rollback.** Target remains authoritative; commit only accepted prefix and restore known boundary on error. **Acceptance:** greedy equivalence and probabilistic rejection-sampling tests.
- [ ] **RS5.5 — Sweep fixed draft lengths.** Start small; sweep trained block lengths (1–12 only where checkpoint supports them). **Acceptance:** per-position acceptance, draft/selector/verifier/sync/KV cost, TTFT/ITL, throughput, VRAM and quality.
- [ ] **RS5.6 — Optional runtime switch.** Keep target-only default. **Acceptance:** unsupported pairs reject explicitly; legacy requests remain unchanged.

## RS6 — Adaptive speculative scheduling

- [ ] **RS6.1 — Offline controller analysis.** Use RS5 per-position acceptance/cost traces. **Acceptance:** held-out predictions improve committed target tokens per second over fixed depth.
- [ ] **RS6.2 — Deterministic policy.** Min/max depth, cooldown, hysteresis, fallback and model identity. **Acceptance:** no unbounded oscillation; explain every choice.
- [ ] **RS6.3 — Adaptive vs fixed A/B.** **Acceptance:** matched agent traces improve latency/throughput without task-quality regression.

## RS7 — Retention and sparse attention

- [ ] **RS7.1 — Close TriAttention oracle gaps.** Compare upstream PyTorch/Triton full formula: norm correction, GQA map, phase, scaling, offsets and modes. **Acceptance:** property tests and golden vectors.
- [ ] **RS7.2 — Validate calibration identity.** Bind to model, quantized artifact, architecture, RoPE/QK norm, dimensions and runtime build. **Acceptance:** mismatches invalidate calibration.
- [ ] **RS7.3 — Compare retention.** Full, recent-window, TriAttention, H2O/SnapKV and delayed-prune/DGE control. **Acceptance:** reasoning/tool workloads and KV-budget sweep against full cache.
- [ ] **RS7.4 — Evaluate Quest page selection.** **Acceptance:** page scoring plus metadata is faster than dense reads on a measured workload.
- [ ] **RS7.5 — Integrate compaction only with lineage.** **Acceptance:** absolute position and slot remain distinct; append, rollback, snapshots and prefix reuse validated.

## RS8 — Exact KV residency, paging and staging

- [ ] **RS8.1 — Model transfer economics.** Determine whether pinned host staging, SSD or multi-GPU transfer beats recomputation. **Acceptance:** per-token transfer cost and reuse estimates.
- [ ] **RS8.2 — Compare VMM, paged KV and MSA.** **Acceptance:** exact parity, attention overhead, segment/page lookup, memory and complexity report.
- [ ] **RS8.3 — Prototype only the winning residency policy.** **Acceptance:** no hot-path allocation/global sync; transfer lifetime and cancellation tests pass.

## RS9 — Vulkan feasibility

- [ ] **RS9.1 — Confirm non-NVIDIA test device.** **Acceptance:** actual device/driver/API/feature inventory; otherwise defer.
- [ ] **RS9.2 — Isolated Vulkan bring-up.** Copy/fill and reduction only; choose host shim vs NASM FFI explicitly. **Acceptance:** clean build, dispatch, sync, teardown and CPU parity.
- [ ] **RS9.3 — Port one validated operator.** **Acceptance:** CPU and CUDA/PTX parity, reproducible shader build and measured performance.
- [ ] **RS9.4 — Backend decision.** **Acceptance:** concrete hardware value exceeds ABI/build/maintenance costs; otherwise close research-only.

## Completion report

Record task ID, commit, source/model/hardware identities, changed files, commands, test output, accuracy class, raw traces, A/B analysis, failure modes, quality/task correctness, residual risk and next atomic task. Research documents do not establish runtime support.
