# Agent handoff — llm.asm model, Engram and platform research program

Copy this entire prompt into the repository coding agent. It is intentionally detailed; execute the first unblocked atomic task and keep the result concise.

---

## Mission

Continue work in `aliasfoxkde/llm.asm` using branch:

`planning/qwen4-lfm25-engram-platform-2026-12`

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

