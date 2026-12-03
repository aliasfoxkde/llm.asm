# llm.asm roadmap: research phase 2

**Task authority:** current atomic task status and acceptance evidence live in [docs/TASKS.md](TASKS.md) and the phase checklists under [docs/tasks/](tasks/README.md). This roadmap is a strategic summary; do not maintain a competing task tracker here.

**Documentation architecture:** [docs/README.md](README.md) is the complete navigation map. Feature claims are governed by [FEATURES.md](FEATURES.md); the long-form agent prompt is [instructions/AGENT.md](instructions/AGENT.md).

Planning doc for the work after the tensor-core prefill. How work is done: [PRACTICES.md](PRACTICES.md). Research behind earlier items:
[research/2026-11-landscape.md](research/2026-11-landscape.md). Temper design: docs/temper.md on the harness branch.

Branches: main holds the inference engine (kernels, host, server) and this roadmap. The Temper harness lives on the harness branch (temper/, docs/temper.md, lessons); its kernel wins reach main only through temper promote plus a reviewed merge or cherry-pick.

Status: todo · doing · done · blocked · dropped. Update the table and the log together. A plan status is not proof of implementation; use the acceptance criterion before marking any capability done.

## Current baseline (2026-11-29)

Ternary-Bonsai-1.7B, RTX 5060 Laptop (8 GB, sm_120), WSL2. llama.cpp = PrismML prism-b12232.

| | llm.asm | llama.cpp |
|---|---:|---:|
| decode, short context | ~345 tok/s | 286 |
| prefill pp512 | ~12,200 (kv8 ~12,400) | 8,942 |
| prefill 4096 | ~8,100 (kv8 ~9,000) | |
| max context | 32,768 (code cap; model trained to 32K) | |
| peak VRAM @32K | FP32 7.8 GB, FP16 4.3 GB, int8 2.5 GB | |
| prefill KL vs FP32 (120 prompts) | 2.5e-4 | |
| wikitext-2 PPL 20x512 | 20.0709 (F16 ref 20.0816) | 20.0751 |

## Existing tasks

Order agreed so far: R1 -> R2 -> R10 (Temper). The rest are candidates.

| ID | Task | Status | Size | Acceptance |
|---|---|---|---|---|
| R1 | **Agent-aware KV engine**: keep a session's KV pinned across tool calls; save/restore KV snapshots to disk (--serve commands); optional compressed snapshots | doing (snapshots done; server use + pinning next) | S-M | multi-turn tool loop never re-prefills the shared prefix; snapshot restore gives bit-identical next-token logits; snapshot size and load time measured |
| R2 | **/v1/responses in scripts/server.py** (text, streaming, tools, previous_response_id) | done | S | Codex CLI and OpenCode run a tool-using task against llm.asm; server tests cover the endpoint |
| R3 | **4-bit V KV cache (k8v4)**, make gpu-kv4: rotated 4-bit V with per-row norm, rotate-q trick, decode + prefill attention on packed data | todo | M | PPL 20x512 and 2x4096 within noise of kv8; prefill KL within noise; decode at 8K >= kv8; 128K fits in <= 6.5 GB |
| R4 | **Context cap 32K -> 131,072**: RING_SLOTS, clean OOM message, YaRN factor override | todo | S | runs at 64K / 100K / 128K (kv8 or kv4); fails cleanly when VRAM is short |
| R5 | **Long-context quality check** past 32K (wikitext-2 test ~280K tokens): PPL at 32K / 64K / 100K / 128K | todo | S | numbers recorded; decide whether >32K is useful for this model |
| R6 | 4-bit K as well (full TurboQuant-style KV) | todo | M | only if R3 passes; same gates as R3 |
| R7 | **Local RLM**: REPL-held document, recursive calls over several engines with prefix cache | todo | M | beats truncation on a long-document QA set; cost measured |
| R8 | **Speculative decoding** with prompt-lookup / n-gram drafts verified by batched kernels | todo | M | greedy output identical; decode speedup on tool-output-heavy prompts |
| R9 | **Grammar masks on the GPU** inside the device-chained argmax | todo | M | JSON mode keeps device chaining; tok/s vs current constrained path |
| R10 | **Temper** self-evolving kernel harness (docs/temper.md, harness branch) | doing | L | milestone 1: gate runner + A/B bench; reproduces a known manual win; never promotes a failing change |
| R11 | Code-mode gateway (MCP tools as typed API, grammar-constrained code, sandbox) | todo | M | candidate |
| R12 | KV document files (Cartridge-like precomputed KV per document) | todo | M | candidate; builds on R1 snapshots |
| R13 | LoRA adapter support -> parametric memory (RPMem-style) | todo | L | candidate |
| R14 | Capability-enforced agent OS (CaMeL rules in the bare-metal OS / ring -1) | todo | L | candidate |
| R15 | Sleep-time memory consolidation using idle GPU time | todo | M | candidate; depends on a memory store |

## Workstream: two-system CPU quantization, GPU compatibility, shared memory and autotuning

This workstream targets two deliberately different platforms:

| System | Hardware | Expected role |
|---|---|---|
| Fedora | Intel i5-13600K, RTX 5060 Ti 16GB, 32GB RAM | AVX2 CPU and CC12.0 GPU baseline |
| Dell Precision T5500 | Intel Xeon X5675, 2× V100 16GB, 96GB RAM reported | SSE4.2-safe CPU and CC7.0 Volta compatibility, multi-GPU and host-memory tests |

Critical gates: the X5675 must not enter AVX2 code; V100 requires a CC7.0-compatible kernel path because the current PTX guide specifies CC8.0+; and the T5500 dual-V100 power/cooling/slot configuration must be verified before stress testing. A CPU can dispatch GPU work using a VRAM-resident expert without copying its weights to RAM, but CPU computation requires host-accessible weights. One canonical host-side table may serve CPU and multiple GPU mappings/staging buffers, but mapped-host accesses still cross the interconnect and must be benchmarked.

Detailed design and atomic work now live in dedicated documents:

- [Two-system hardware and heterogeneous memory architecture](research/2026-12-03-heterogeneous-memory-residency.md)
- [CPU quantization and hybrid research](research/2026-12-03-cpu-quant-hybrid.md)
- [Full implementation strategy](planning/2026-12-03-inkling-cpu-gpu-quant-autotune.md)
- [Task index and phase checklists](TASKS.md)
- [Feature/support matrix](FEATURES.md)
- [Benchmark protocol](benchmarks/README.md)

| Phase | Focus | Current task list |
|---|---|---|
| P0 | Source, hardware, model and baseline inventory | [Phase 0](tasks/phase-0-source-hardware-model-baseline.md) |
| P1 | CPU ISA dispatch, CPU Q8/Q4 and quality validation | [Phase 1](tasks/phase-1-cpu-dispatch-quantization.md) |
| P2 | RTX/Volta kernel compatibility and multi-GPU topology | [Phase 2](tasks/phase-2-gpu-architecture-multigpu.md) |
| P3 | Shared host tables, per-GPU caches, expert residency and hybrid scheduling | [Phase 3](tasks/phase-3-shared-memory-expert-residency.md) |
| P4 | First-run discovery, autotuning, profile persistence and rollback | [Phase 4](tasks/phase-4-autotuning-profiles.md) |
| P5 | Configuration modes, CLI, profiles and dashboard | [Phase 5](tasks/phase-5-configuration-ux.md) |

The phase files are authoritative for task status. All six phases begin as todo until execution evidence is recorded. Recommended sequence: P0 -> P1/P2 baselines -> P3 -> P4 -> P5; some P1 and P2 inventory work can proceed independently after P0, but hybrid work depends on separately verified backends.

## Open questions

- Which exact Inkling GGUF/adapter revision is the primary target, and what are its tensor types, architecture, adapter precision and loop/pass semantics?
- Does the target checkpoint include a trained PLE/Engram table, a separate runtime n-gram cache, or both? What are exact table shape, dtype, row hashing and access locality?
- Does the T5500's installed dual-V100 configuration meet power, cabling, airflow and cooling requirements? What PCIe links and P2P paths are actually negotiated?
- Can a Volta-specific kernel subset execute the target model at acceptable performance, or should V100 serve as an independent CUDA/multi-GPU research target only?
- Does CPU gather plus batched H2D outperform direct mapped-host random reads for the real PLE access pattern?
- Does CPU expert execution or concurrent CPU/GPU expert execution improve end-to-end throughput after staging and synchronization?
- Which model quantization and KV precision produce the best quality/throughput/memory Pareto point on each system?

## Progress log

Newest first. One line per meaningful step: date, ID, what changed, commit.
- 2026-12-03 — DOC: established layered documentation and AI workflow system: concise root README, docs map, FEATURES/TASKS, atomic P0–P5 checklists, cross-cutting DOC governance tasks, canonical agent instructions, AI work records, four repository skills, tool inventory, memory/knowledge/history/decision records and templates. Skill/client discovery and actual tool availability on both hosts remain unverified.

- 2026-12-03 — Planning: extended the CPU/GPU workstream to cover the Fedora i5-13600K/RTX 5060 Ti and Dell T5500/X5675/dual-V100 targets; documented CC7 Volta and SSE4.2 compatibility gates, T5500 power/cooling checks, upstream/PTX source strategy, shared host-table access and expert residency. Documentation-only; implementation remains pending. Docs commit series: 42d5999..908dcca.
- 2026-12-03 — Planning: added CPU quantization, hybrid execution, benchmark protocol and first-run autotuning workstream; implementation remains pending.
- 2026-12-01 — GPU sampling: temperature + top-p on the GPU (sample_tp after argmax, inside the graphs, device chaining kept), bit-exact with the CPU sampler (84/84 CLI sequences, 8/8 server replies, 200/200 kernel cases); sampled decode +22-24% (int8 KV short 287 -> 357, 2.3K ctx 251 -> 309 tok/s), within 3-5% of greedy. Found via asmcode's tok/s readout.
- 2026-11-30 — R10: promoted Temper run 20261129-215337-matmul_t2q_mma3 (vectorized-permuted-xscale-smem-loads) onto 4aa52a0: re-judged there, class exact, matmul_t2q_glu x1.012, matmul_t2q_mma3 x1.027 (replicated x1.032), identical120 passed; test_ptx ALL PASS, regress 19/19; branch promote/20261129-215337-matmul_t2q_mma3 (cherry-picked 72815af).
- 2026-11-29 — R10: Temper run 6 kept its first real change: mma3 vectorized scale loads, bit-exact, x1.023 replicated (72815af on temper/20261129-215337-matmul_t2q_mma3, not promoted); near-miss x1.016 queued for composition.
- 2026-11-29 — R10: runs 4 (matvec, k=3 parallel, 12 ideas) and 5 (mma3, k=2) kept nothing; decode matvecs are near what their size allows (levers left: host-level fusion / per-shape geometry); mma3 is at 29% of int8 peak with repeatable +1-2% ideas below the margin. Harness: proposer API errors are non-attempts and halt the run.
- 2026-11-29 — R10: Temper parallel search merged (parallel agent): --k/--mode parallel, diverse technique angles steered by the lesson library, search frontier with near-miss expansion (tree.json), run budget --max-cost; selftest incl. parallel + frontier cases; readers-writer GPU lock, paired KL gate with SE allowance, transient CUDA retries, temper clean for finished runs only (242a0c0..1bce0c2).
- 2026-11-29 — R1 part 1 done (parallel agent): SAVE/LOAD KV snapshots in --serve for CPU and all GPU KV formats (validated header, model hash, checksum); bit-identical tokens and logits after restart; 147/147 snapshot checks, regress 19/19. 2000-token prefix: LOAD 73 ms vs prefill 218 ms (f32), 22 vs 207 ms (kv8), 41 vs 805 ms (kv16) (7bfca7b).
- 2026-11-29 — R2 done (parallel agent): /v1/responses (+ GET/DELETE stored responses, streaming events, function tools, previous_response_id, JSON formats, reasoning items) over the chat-completions core; 15 tests; Codex CLI 0.172 tool round trip works against tb17 on the GPU (model_reasoning_effort = minimal); fixed a split-<think> streaming leak (6fa861a..64d2c12).
- 2026-11-29 — R10: launch-geometry contract for matvec_t2q (f70a06c); read-only DRAM ceiling measured at 333 GB/s (needs >= 416 blocks in flight).
- 2026-11-29 — R10: Temper run 2 (matvec_t2q, 2 steps): nothing kept; 4 DRAM-efficiency ideas measured as no gain and recorded. Judge hardened: replicated kernel wins, two-estimator e2e guard, negative lessons kept.
- 2026-11-29 — R10: Temper run 1 (matvec_t2q): kept a x1.28 'win' that was a warm-L2 benchmark artifact (x1.0 from DRAM); benchmark now DRAM-resident, artifact added to the self-test, branch dropped.
- 2026-11-29 — R10: Temper milestone 1 built (temper/: judge with 8 gates, sandboxed proposers, replays self-test, lessons seeded from manual history).
- 2026-11-29 — planning: research notes, roadmap, practices and Temper design written (docs/).
- 2026-11-29 — README: tensor-core prefill numbers, test counts, new scripts (1813bbd).
- 2026-11-29 — GPU tensor-core prefill: mma3 per-32, fused gate/up GLU, FA2 f16 attention; pp512 ~12,200 tok/s, KL 2.5e-4 (0da4c90).
- 2026-11-29 — opt-in PDL build make gpu-pdl, ~+2% decode (b829164).
- 2026-11-28 — int8 KV cache make gpu-kv8 (6491887).
