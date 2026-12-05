# Agent instructions for llm.asm

These instructions apply to coding agents working in this repository. Read this file before making changes.

## Mission

Deliver a correct, low-overhead inference engine and turnkey local API. For Parallel Chat Architecture, optimize **one logical generation stream using cooperative parallel workers** first. The workers share one authoritative target state/KV lineage and one ordered token-commit path. Independent multi-session serving is optional and separate.

## Required reading

Before touching relevant code, read:

1. [README.md](README.md)
2. [docs/README.md](docs/README.md)
3. [docs/ROADMAP.md](docs/ROADMAP.md)
4. [docs/PRACTICES.md](docs/PRACTICES.md)
5. [01-qwen3-inference/GPU.md](01-qwen3-inference/GPU.md)
6. The relevant implementation plan under [docs/planning](docs/planning/)

For speculative / serving work, also read:

- [Parallel Chat Architecture research](docs/research/2026-12-parallel-chat-architecture.md)
- [Parallel Chat Architecture plan](docs/planning/2026-12-parallel-chat-architecture.md)
- [Inkling / DFlash2 research](docs/research/2026-12-02-inkling-dflash2.md)
- [Inkling / DFlash2 implementation plan](docs/planning/2026-12-02-inkling-dflash2-rtx5060ti.md)

## Execution protocol

1. Inspect the current branch, working tree, repository state and existing code before proposing changes. Preserve user work; never overwrite unrelated changes.
2. Confirm what is implemented, partially implemented, planned, or broken. Documentation is not proof of runtime support.
3. Map the relevant call path: CLI -> server -> engine protocol -> model loader -> target execution -> KV/cache -> sampler -> response stream -> tests.
4. Run current build/tests and capture a no-change baseline before optimizing.
5. Write/update the atomic task and its measurable acceptance criteria.
6. Start the first unblocked implementation task in the current authorized branch. Do not stop after producing a plan or asking for approval when the task is already specified.
7. Change one logical unit at a time. Add the smallest useful test before integrating new kernel or runtime behavior.
8. Run relevant tests and end-to-end benchmarks. Keep raw results, environment manifest, model hashes and exact commands.
9. Update roadmap status, progress log, research and user-facing docs with every meaningful result.
10. Provide a concise handoff: completed, measured, files/commits, remaining blockers and next atomic task.

Do not enter repetitive speculative reasoning loops. Resolve choices with first principles, repository evidence, minimal prototypes and deterministic tests. When two approaches are similarly plausible, choose the simpler reversible implementation and benchmark it.

## Parallel Chat Architecture requirements

### Cooperative single-logical-session default

- Default to one logical generation request; queue additional independent requests.
- The one request may use multiple cooperating CPU/GPU workers to execute dependency-safe work in a target step or speculative round.
- Maintain one authoritative target model state/KV lineage and one canonical ordered token-commit stream.
- Partition safe tensor tiles, attention blocks, MoE expert branches, quant/dequant and staging; use explicit barriers/reductions.
- Workers must never independently sample separate continuations and concatenate their text. The target verifier/commit stage alone advances authoritative output state.
- Keep deterministic serial execution as a reference and fallback.
- Treat cooperative worker width, CPU intra-op threads, GPU streams and independent session count as separate controls.
- Optimize committed target tokens per total wall-clock time, not draft acceptance rate alone.

### Optional multi-session mode

- Require explicit configuration of the active session limit.
- Use continuous batching only when the scheduler supports it and benchmarks demonstrate benefit.
- Report aggregate tok/s and per-session tok/s separately, along with queue time, TTFT, p50/p95 latency, fairness and peak VRAM.
- Never infer linear scaling from N cooperative workers or N independent sessions. Measure the critical path, resource bottlenecks, barriers and shared memory bandwidth.
- Preserve the default one-session path and its performance.

### Speculative decoding

- The target model is authoritative. The drafter only proposes.
- Greedy speculative output must match target-only output.
- Sampling must preserve the target distribution, including correct acceptance and residual sampling.
- Measure draft, verify, synchronization, cache update/rollback, and total wall-clock time.
- Record acceptance by position and current accumulated context length.
- Never treat accepted-token count as a multiplicative speedup.
- Test prompt length and decode-position/context growth as separate factors.
- Do not implement an advanced verifier or overlapping schedule before a simple exact reference verifier exists.

### Context/token efficiency

- Start with deterministic structural compaction of known tool outputs.
- Preserve code, commands, errors, stack traces, file paths, line numbers, IDs and structured JSON.
- Keep the raw result accessible and maintain provenance.
- If a filter fails, pass through the original content.
- Never rewrite arbitrary user prompts by default or mutate immutable prompt-cache prefixes.
- Measure token savings using the target tokenizer and include compactor latency and downstream task correctness.
- Review RTK's exact component/version/license before using or linking any component; the CLI editions, pipeline engine and Proxy have different licensing boundaries.

### VIVERE / OpenCodifier integration

- Keep cross-repository integrations optional and versioned.
- Capture token-aligned target states/logits and target model/quantization/tokenizer provenance for speculator training.
- Do not treat lossy rank-8 cards as a replacement for full-fidelity training tensors without an ablation.
- Use OpenCodifier/JEV as a routing prior only after inspecting real evaluation artifacts; retain a general-adapter fallback and runtime acceptance feedback.
- Select adapters at request boundaries initially. Do not switch mid-generation without correct cache/state invalidation.

## Branch, commits and documentation

- Work only on the branch authorized by the task. Do not merge to main or create unrelated branches without instruction.
- Preserve existing author/commit conventions; do not add AI co-author attribution.
- Keep commits atomic with a meaningful subject and measured effect when known.
- Never commit model weights, build artifacts, private datasets, credentials, tokens or raw user conversations.
- Do not claim a benchmark result without model revision/hash, hardware, software version, context, sampling, concurrency and raw evidence.
- Update [docs/ROADMAP.md](docs/ROADMAP.md) task state and progress log together.
- Keep proposed work clearly labeled as proposed until implementation and acceptance gates pass.

## First action for the current Parallel Chat workstream

Follow Phase 0 in [the Parallel Chat Architecture plan](docs/planning/2026-12-parallel-chat-architecture.md):

1. Map current threads/workers precisely: request concurrency, CPU intra-op threads, GPU kernel parallelism, MoE expert dispatch, streams and speculative branch width.
2. Inspect server/session-pool behavior and existing API support.
3. Inspect R20/DFlash2 implementation state and target feature access.
4. Run current tests and reproduce the published RTX 5060 Ti Pi-adapted Inkling reference where possible.
5. Determine what telemetry already exists.
6. Implement R23 telemetry/replay if missing, including separate metrics for cooperative workers and independent sessions.
7. Implement R24 one-logical-request API/server admission and queue configuration, without forcing one worker.
8. Once the Inkling target executor and telemetry are usable, implement R35/R36 cooperative one-stream work graph and worker-count sweep. This takes priority over multi-session serving and adapter-router expansion.
9. Add R37 OMP packaging only after the local/provider API and both model profiles are validated.

Do not begin with a large framework rewrite. Establish a working, measurable path and extend it incrementally.


## Consolidated model and platform program

For new Qwen4/Engram, LFM2.5, VIVERE, ARM/mobile or multi-device work, read the consolidated roadmap and atomic task register linked from `docs/README.md`. The dedicated agent handoff defines the first audit/baseline sequence. Preserve R1–R37 and do not treat planned model support as implemented.
