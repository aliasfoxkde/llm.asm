# Agent handoff — TriAttention KV-cache research and implementation

## Objective

Research and implement an opt-in TriAttention KV-cache compression path for llm.asm, ultimately enabling longer and faster single-agent sessions without silently corrupting model context.

The user's primary target is one long-running agent that manages repositories, applications, tools and infrastructure through Platform-Architecture. Optimize useful task completion, recall, latency and memory—not a headline tok/s number in isolation.

## Branch and scope

Repository: aliasfoxkde/llm.asm

Branch: research/triattention-kv-compression-2026-12

Draft PR: https://github.com/aliasfoxkde/llm.asm/pull/6

Base branch at creation: planning/inkling-cpu-quant-hybrid-autotune
Base commit: b7737f81494216603201bb1301a3b328aa7ed73b

Start by reading:
- docs/research/triattention/README.md
- docs/research/triattention/technical-audit.md
- docs/research/triattention/integration-architecture.md
- docs/research/triattention/roadmap.md
- docs/research/triattention/tasks/phase-ta.md
- docs/research/triattention/source-lock.json

Check the branch, worktree, current HEAD, and latest active implementation branch before proceeding. Preserve existing user/agent work. Do not reset, rebase destructively, or force-push.

## Existing prototype

The branch includes a standalone float64 NumPy reference:
- scripts/triattention_reference.py
- scripts/test_triattention_reference.py

The reference has tests for:
- trig score equivalence with direct RoPE dot products;
- split-half and interleaved RoPE layout equivalence;
- GQA normalize-then-max grouping;
- deterministic top-budget selection with protected prefix and recent window;
- paired K/V compaction with original absolute positions;
- invalid shapes and impossible protection budgets.

Run:

    python -m unittest -v scripts/test_triattention_reference.py

Do not replace this oracle with an unvalidated GPU implementation. Keep it as the scoring and selection reference.

## First implementation target

Target only the existing standard dense Qwen3 RoPE attention path. Do not start with:
- Inkling attention using learned relative bias / attention sink;
- Qwen3.5, Bonsai or other hybrid SSM/linear-attention architectures;
- MLA or other unsupported cache layouts;
- speculative decoding.

TriAttention is orthogonal to speculative decoding and KV quantization.

## Immediate work

### TA2 — Calibration artifact

1. Inspect the current model exporter and .asmbin header/metadata.
2. Define a versioned calibration artifact schema.
3. Capture per-query-head pre-RoPE Q statistics after any QK normalization, exactly matching the target model runtime.
4. Record complex mean components and mean magnitude per layer/head/frequency.
5. Record model hash, architecture, all dimensions, head mapping, QK-norm semantics, RoPE theta/scaling, frequency layout, capture dtype, calibration corpus fingerprint/token count, and tool version.
6. Validate stats against the exact quantized/exported model. Hugging Face model weights may be a source, but do not assume the statistics transfer without a measured check.
7. Test calibration across code, repository documentation, chat, reasoning and tool-heavy prompts. Report per-head concentration and score reconstruction quality.

Do not hook or modify production runtime paths just to obtain calibration until the cleanest offline/native capture seam is identified and documented.

### TA3 — Offline quality evaluation

Before runtime integration, make a workload suite representing the user's actual agent:
- retrieve an older fact after many intervening turns;
- find a code symbol or config from a previously read file;
- use an old tool result to complete a later operation;
- cross-reference several files;
- long document analysis and synthesis;
- multi-turn repository modification and test repair;
- reasoning workloads with older intermediate state.

Compare full attention, recent-window retention, and TriAttention with the same model, tokenizer, template, generation settings and prompt. Sweep budgets and pruning cadence. Record task success, answer correctness, citation/line accuracy, tool-call correctness, recall failure type, peak memory and wall-clock completion time.

Do not promote a budget based only on MATH/AIME results.

## Non-negotiable cache semantics

Current llm.asm uses the token absolute position both as the RoPE position and as the physical cache row. This must be split before any compaction:

- absolute_position: monotonically increasing token position used for Q RoPE.
- kv_slot / kv_len: compact storage slot and retained KV count.

K and V are always selected and compacted together. Stored K is already RoPE-rotated. Never rotate it again when moving rows. Future Q must use its original absolute position, not its compact slot.

Preserve retained token IDs/original positions in metadata. All layers must agree on the same keep set for a given token-level selection policy.

The existing GPU cache is allocated to maximum context. Moving rows to the front does not return VRAM. A valid implementation must demonstrate actual smaller allocation or physical block reclamation.

## Prefix and session semantics

The current serving engine uses longest-common-prefix reuse over a dense prompt token sequence. A pruned KV cache is sparse and cannot be represented as a dense prefix without additional metadata.

Do not integrate into scripts/server.py until there is an explicit session-aware interface that ties the cached sparse KV state to session ID, revision, model identity, retained original token positions and transcript head.

The existing single-session optimization workstream/PR #5 is related but separate. Coordinate the contracts before merging; do not introduce competing transcript or cache ownership.

## Forbidden shortcuts

- Do not copy the vLLM worker/scheduler monkey-patches wholesale.
- Do not claim that cache row shuffling saves device memory.
- Do not use a compact slot as a RoPE position.
- Do not average Q statistics across GQA groups as a substitute for paper normalize-then-max.
- Do not prune prompt tokens in the first conservative mode.
- Do not port to Inkling or hybrid models.
- Do not combine KV8 and token pruning until FP32 score parity and retention quality are understood.
- Do not turn on compression by default.
- Do not claim quality equivalence from a narrow benchmark.

## Integration constraints

Keep initial work isolated. Allowed paths for this phase:
- docs/research/triattention/**
- scripts/triattention_reference.py
- scripts/test_triattention_reference.py
- scripts/triattention_calibration/** (only after artifact schema review)
- scripts/test_triattention_*.py

Do not modify these without a separately reviewed integration plan:
- shared/transformer.asm
- shared/gpu.asm
- shared/kernels.ptx
- shared/kernels_t2.ptx.inc
- 01-qwen3-inference/main.asm
- 01-qwen3-inference/serve.asm
- scripts/server.py
- Makefile or CI workflows
- active P0/P1/P2/P3/P7/P8 workstreams

## Required report

For each phase, report:
1. starting/ending SHAs;
2. files touched;
3. exact commands and tests run;
4. measured results vs estimates;
5. calibration and model identity;
6. quality/recall tradeoff;
7. VRAM/latency effect, including scoring and compaction overhead;
8. unresolved architecture blockers;
9. next atomic tasks.

The first follow-up should complete TA2.1–TA2.3 and update the task register. Do not jump to engine integration.
