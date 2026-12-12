# Agent handoff — llm.asm model, Engram and platform research program

Reference handoff for the full research program. For routine execution, use the concise dispatch at the end; the repository documents remain authoritative.

---

## Mission

Continue work in `aliasfoxkde/llm.asm` using branch:

`research/adapter-aligned-speculation-engram`

The branch contains documentation and research planning only. Your job is to audit it, validate claims against the current code and primary sources, then begin the first authorized atomic task after capturing a no-change baseline. Do not implement an entire model family or rewrite the runtime in one pass.

## Required reading

1. `AGENTS.md`
2. `docs/README.md`
3. `docs/PRACTICES.md`
4. `docs/ROADMAP.md`
5. `docs/audits/2026-12-05-repository-state-audit.md`
6. `docs/planning/2026-12-platform-architecture-roadmap.md`
7. `docs/planning/2026-12-atomic-task-register.md`
8. `docs/planning/2026-12-engram-artifact-and-benchmark-contract.md`
9. `docs/research/2026-12-model-architecture-landscape.md`
10. `docs/research/2026-12-engram-vivere-transfer.md`
11. `docs/research/2026-12-reference-projects.md`
12. Existing Inkling/DFlash2 and Parallel Chat plans linked from the docs index.

## Additional required reading for this research branch

13. docs/research/2026-12-recurrent-depth-qwen4.md
14. docs/research/2026-12-adapter-aligned-speculative-decoding.md
15. docs/architecture/2026-12-adaptive-inference-controller.md
16. docs/research/2026-12-engram-vivere-retrieval-optimization.md
17. docs/audits/2026-11-29-vivere-audit-summary.md

18. docs/research/2026-12-compact-latent-reasoning.md
19. docs/research/2026-12-qwen4-rco-quantization-and-loop-adapter-review.md
20. docs/research/2026-12-qwen4-codesec-reap-review.md
19. docs/research/2026-12-joint-reasoning-throughput-research-program.md

## Hard constraints

- Inspect branch, HEAD, remotes, working tree and existing user changes before editing. Never overwrite unrelated work.
- Keep `main` unchanged. Do not merge the planning branch.
- Preserve existing R1–R37 roadmap IDs and the current Ternary-Bonsai regression baseline.
- No AI co-author/attribution lines; follow repository author/commit conventions.
- Never commit model weights, datasets, raw conversations, secrets, API keys or large benchmark dumps.
- Do not claim a model is supported because a parser recognizes its GGUF.
- Do not conflate llm.asm results with the separate llama.cpp fork, external provider results, or user benchmark runs.
- Run only one heavy GPU job at a time under the existing GPU lock and thermal rules.
- Accuracy comes first. Preserve exactness/KL/PPL/task quality gates and deterministic fallback.
- Keep model-specific state and kernels isolated behind architecture adapters.
- External repositories are references/oracles, not production dependencies by default. Check exact commit and license before adapting code.
- DFlash2, DSpark, MTP, EAGLE and n-gram speculation are distinct methods. Never treat them as aliases.
- Qwen3.8 Engram cannot be directly substituted into Qwen4. VIVERE claims are training material, not direct Engram rows.
- LFM2.5 has short-convolution state and GQA; do not reuse Qwen4 Engram/Gated DeltaNet/QSA logic.
- Active parameter count is not total memory. Include weights, experts, KV/recurrent state, Engram, draft, workspace, driver and cache.
- Phone virtual RAM is not physical RAM. Validate exact SM6475 operator coverage and thermals.
- Do not claim novelty for looped latent-slot refinement, draft/verify overlap, draft/KV-transfer overlap or intermediate verification without a direct prior-art comparison (LOTUS, LLoCoT, PaPaSpec, SpecStream and VIA-SD are mandatory review items).
- CPU threads, cooperative work width, GPU streams and independent sessions are separate resources/modes. Never claim a worker-count multiplier or mix single-request and aggregate-session throughput.

## Execution sequence

### Step 1 — Repository audit and baseline
- Run `git status --short --branch`, `git rev-parse HEAD`, `git remote -v`, `git branch -avv`.
- Confirm this branch is checked out and identify any uncommitted user changes.
- Map the runtime path from CLI/server through engine protocol, loader, forward, cache/state, sampler and response stream.
- Inspect current supported model/quant paths in code, not README claims.
- Inspect the exact current upstream delta from `alesha-pro/llm.asm` and parent CUDA fork `ryasrk/llm.asm`.
- Review PR #1 and the older `planning/inkling-cpu-quant-hybrid-autotune` branch for overlapping/unmerged docs. Do not merge them blindly.
- Run the existing CPU tests and safe GPU baseline. Record exact command, commit, model revision/hash, GPU/driver, context, sampling, warmup, thermal state and raw output.
- Reproduce the user's RTX 5060 Ti run separately from the repository's historical 8GB RTX 5060 Laptop / WSL2 results.

### Step 2 — Validate research and reference code
- Pin exact revisions of llama.cpp, vLLM, SGLang, FlashInfer, FlashAttention, CUTLASS, Triton, tinygrad, MLC LLM, ExecuTorch, AWQ/Marlin and model repositories.
- Inspect code paths and licenses; record file/symbol references and whether each insight is adopted, adapted, deferred or rejected.
- Verify Qwen4 and LFM2.5 tensor inventories, tokenizer/template, sampling defaults, quant type IDs and sidecar compatibility from exact files.
- Audit VIVERE's current extraction schema and pipeline before defining the export adapter.
- Update research docs with verified findings and mark unverified claims explicitly.

### Step 3 — Select one vertical slice
- Do not start Qwen4, LFM2.5, Inkling, VIVERE, mobile and multi-node implementation simultaneously.
- Complete P0/P1 prerequisites first.
- Recommend LFM2.5 first if the product priority is a high-throughput alternative architecture and agent demo; recommend Qwen4 first if Engram/knowledge transfer is the differentiator. Confirm with the owner only if evidence reveals a material trade-off that cannot be resolved by a small reference spike.
- The first runtime target must be text-only and have a trusted reference executable.

### Step 4 — Implement atomically
- Select the next unblocked task in `docs/planning/2026-12-atomic-task-register.md`.
- Write a task note with prerequisites, exact files, tests, acceptance and rollback.
- Add a small reference test before wiring new operators into production.
- Implement one operator/state transition/format type at a time.
- Keep new model path behind an explicit feature/model capability gate.
- Run unit, architecture, regression, numerical, task-quality and end-to-end tests appropriate to the change.
- Record failed attempts and near-misses; do not repeat them without a changed hypothesis.
- Update task status and `docs/ROADMAP.md` log in the same logical change.

### Step 5 — Benchmark and handoff
- Interleave A/B runs, report medians and variance, freeze binaries during long evals.
- Record useful task completion, not only tok/s.
- Report single-request decode separately from multi-session aggregate throughput.
- Report prefill, TTFT, p50/p95 inter-token latency, peak RSS/VRAM, disk footprint, I/O, energy and thermal state.
- Provide: completed tasks, commit hashes, files changed, exact tests, benchmark evidence, known limitations, blockers and next atomic task.
- Do not say "done" without acceptance evidence.

## First atomic tasks

Start with P0-01 through P0-05. These are read-only inventory tasks. Then P0-06/P0-07 baselines, with only one GPU workload at a time. Do not jump to Engram kernels or LFM model execution before P1 contracts and P2 format validation.

## Expected first handoff

A concise report containing:
- exact branch/HEAD and clean/dirty state;
- runtime call-path map;
- actual supported-model/format matrix;
- existing tests and pass/fail baseline;
- benchmark provenance table;
- upstream/parent divergence report;
- external code reference ledger with pinned revisions/licenses;
- first model vertical-slice recommendation;
- next three unblocked atomic tasks.

## New research execution sequence — do not skip the gates

1. **Reference audit:** inspect the exact Qwen4 looped checkpoints and repositories linked in the recurrent-depth document. Pin revision, license, base model/tokenizer, loop window, sidecar schema, architecture and evaluation environment. Public Hugging Face artifacts are research candidates, not automatically safe or compatible dependencies.
2. **Reference reproduction:** reproduce native Qwen4 T=0 and available looped T=2/T=3 using the artifact's own reference runtime. Compare output quality, wall time, visible/internal tokens, VRAM/RAM and per-pass state. The public H100 scorecard is not the user's RTX 5060 Ti result.
3. **Loop semantics:** produce a pass-indexed map of prelude/core/coda, Gated DeltaNet state, QSA KV, MoE routing, PLE placement and cache slots. Do not begin low-level implementation before these semantics are understood.
4. **Reasoning substitution test:** compare external-only reasoning settings with internal T=1/2/3 and hybrid variants on identical tasks. The proposed 50% visible-token reduction is a hypothesis, not an acceptance criterion by itself. Quality-matched wall time is the primary gate.
5. **Adapter alignment:** specialize the effective target for the intended harness first; then train/validate the loop adapter against that target. Keep base immutable. Do not assume adapters commute or public loop sidecars interoperate.
6. **Speculator alignment:** capture traces from the final adapted target, train a matching drafter, and sweep draft lengths 1..12. Compare base-trained and adapter-aligned drafts; include loop depth in the compatibility manifest.
7. **Hybrid methods:** evaluate MTP, EAGLE-3, DFlash2, DSpark, XPress and n-gram proposals separately behind one exact verifier. Candidate fusion is later work and must beat the strongest isolated baseline in end-to-end committed tokens/sec.
8. **AIC/OpenCodifier:** use exact deterministic bypasses first; run in shadow mode; calibrate task/complexity routing; select the minimum validated loop/speculation profile. Never bypass novel reasoning based only on classifier confidence.
9. **Memory paths:** optimize native Engram direct row gathers without ANN; optimize VIVERE semantic records with lexical/metadata narrowing + ANN/graph retrieval + exact rerank. Keep both separate.
10. **Commit docs and evidence:** update roadmap and task status only with reproducible artifact hashes, exact commands, task/quality results, hardware manifest and acceptance evidence. No model weights or private datasets in Git.

## Compact reasoning and presentation requirements

- Keep internal latent computation, external reasoning text, machine-readable execution trace and user-facing explanation as four distinct concepts.
- Compare verbose CoT, Caveman-like textual condensation, typed intermediate state, continuous latent reasoning, discrete latent codes and learned pause/segment compression. Do not treat a shorter prompt or cryptic shorthand as equivalent to a trained latent representation.
- Inspect Coconut, CoLaR, Latent Thought Flow, SPOT and DLR; reproduce one method first before adding Qwen4-specific workspace changes.
- Test whether latent states causally influence correct answers with deletion/zeroing/shuffling/replacement interventions and matched controls. A decodable latent trace is not proof of useful reasoning.
- Route via exact deterministic OpenCodifier fast paths, then cheap calibrated task classification, then the minimum validated target/loop/representation profile. Keep an always-available safe fallback.
- Keep `thinking_mode`, `loop_count`, `reasoning_representation` and `explanation` independent. Begin with per-request routing. Per-token/per-chunk depth changes require pass-indexed recurrent-state/cache continuation tests first.
- When a user asks to see reasoning, produce a concise evidence-linked decision/explanation artifact based on actual assumptions, cited evidence, tools and checks. Do not expose raw latent activations or claim the summary is a verbatim transcript of internal computation.
- Do not assume "medium or lower on average" or "2x faster overall". Qwen4's model card specifically warns that lower reasoning effort can increase multi-turn task time when it causes failures and retries. Evaluate quality-matched successful-task latency and tasks/minute with recovery included.
- Never add token savings, loop-depth gains, draft acceptance and kernel speedups as independent multipliers. Benchmark the combined system end to end.



## Research-paper and cooperative-throughput addendum

Use the joint reasoning/throughput program as the controlling research protocol. It supersedes informal intuitions about “more threads” or “medium reasoning on average” with testable hypotheses and named acceptance evidence.

Required sequence:
1. Complete W-01 prior-art/novelty matrix, including LOTUS, LLoCoT, PaPaSpec, SpecStream and VIA-SD. Update the papers' limitations and exact hardware/model scopes.
2. Complete W-02..W-05 hardware manifests, metric definitions, serial traces and dependency graph before scheduler implementation.
3. Complete W-06..W-08 independent CPU-thread, cooperative-width, GPU-stream/transfer and expert-execution experiments. Do not change multiple dimensions at once.
4. Use W-09/R35 to build a feature-gated cooperative scheduler with serial output/state parity. Use W-10/R36 for a phase-aware elastic policy.
5. Keep AIC's request-level selection of external reasoning, T, K/R and drafter separate from WorkerPolicy's phase-level resource assignment.
6. Use W-11 to evaluate compatible target-priority overlap against sequential and relevant published baselines. PaPaSpec/SpecStream are not optional citations when their mechanisms overlap the proposal.
7. Use W-12..W-15 to evaluate joint tuning, quality-matched single-request performance, hardware transfer, energy and contention.
8. Complete W-16 and PUB-01..PUB-06 before drafting quantitative paper claims.

The unit of success is a correct completed task. Report:
- successful-task latency including retries/tool calls;
- successful tasks/minute;
- single-request committed target tok/s and p50/p95 inter-token latency;
- TTFT/prefill;
- aggregate multi-session throughput separately;
- memory, power, thermals and resource contention.

Do not report speculative accepted-token counts as committed output throughput. Do not count parallelism in a way that permits multiple workers to commit conflicting outputs. Keep one canonical target state and commit path.

Paper selection:
- Paper A tests adaptive recurrent/latent reasoning.
- Paper B tests cooperative single-stream scheduling.
- Paper C tests whether joint compute/resource allocation adds value beyond independently tuned A and B.
Advance only the paper(s) with a defensible novelty boundary, controlled ablations, declared quality margins, paired confidence intervals, a raw artifact pack and clean reproduction. If the nearest prior art already covers the contribution, narrow or drop the claim.


## Qwen4 expert pruning follow-up

Read the [CodeSec-REAP review](../research/2026-12-qwen4-codesec-reap-review.md) and [RCO/loop-adapter review](../research/2026-12-qwen4-rco-quantization-and-loop-adapter-review.md). Execute QX and I tasks from the atomic register only after verifying the exact source artifacts and prerequisites. The Mubit model card was not retrievable in the review; do not infer its exact recipe from the model name.


## Concise dispatch

Read AGENTS.md, docs/README.md, docs/ROADMAP.md and the relevant research/plan. Continue on research/adapter-aligned-speculation-engram; execute the next unblocked QX/RL/LT/AD/X task, prioritizing public artifact reuse and exact license/lineage audits. For domain specialization, compare base-only with one joint adapter first; automatic routing and adapter-specific drafters require measured wins over simpler shared-base/shared-drafter baselines. Update task evidence/history, validate and commit. Do not claim unverified support or performance.


## New research dispatch notes

- Quantization: read the APEX/GPTQ/RCO review and QX-18..QX-24. Compare matched bpw/memory and exact runtime kernels.
- Training: read the RL review and RL-01..RL-10. Reuse public adapters/recipes, build verifiers, then train.
- LiteRT: read LT-01..LT-10. Inspect dynamic LoRA, MoE residency, fusion and MTP exactness; do not add LiteRT as a dependency by default.
- Speculation with adapters: execute X-15 onward. Start with one shared drafter across profiles; only specialize the drafter when acceptance and wall-time evidence justify it.
