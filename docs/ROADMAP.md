# llm.asm roadmap: research phase 2

Planning doc for the work after the tensor-core prefill. How work is done: [PRACTICES.md](PRACTICES.md). Research behind each item:
[research/2026-11-landscape.md](research/2026-11-landscape.md). Temper design: `docs/temper.md` on the `harness` branch.

Branches: `main` holds the inference engine (kernels, host, server) and this roadmap. The Temper
harness lives on the `harness` branch (`temper/`, `docs/temper.md`, lessons); its kernel wins
reach `main` only through `temper promote` plus a reviewed merge or cherry-pick.

Status: `todo` · `doing` · `done` · `blocked` · `dropped`. Update the table and the log together.

## Current baseline (2026-11-29)

Ternary-Bonsai-1.7B, RTX 5060 Laptop (8 GB, sm_120), WSL2. llama.cpp = PrismML `prism-b12232`.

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
| R1 | **Agent-aware KV engine**: keep a session's KV pinned across tool calls; save/restore KV snapshots to disk (`--serve` commands); optional compressed snapshots | doing (snapshots done; server use + pinning next) | S-M | multi-turn tool loop never re-prefills the shared prefix; snapshot restore gives bit-identical next-token logits; snapshot size and load time measured |
| R2 | **`/v1/responses` in `scripts/server.py`** (text, streaming, tools, `previous_response_id`) | done | S | Codex CLI and OpenCode run a tool-using task against llm.asm; server tests cover the endpoint |
| R3 | **4-bit V KV cache (k8v4)**, `make gpu-kv4`: rotated 4-bit V with per-row norm, rotate-q trick, decode + prefill attention on packed data | todo | M | PPL 20x512 and 2x4096 within noise of kv8; prefill KL within noise; decode at 8K >= kv8; 128K fits in <= 6.5 GB |
| R4 | **Context cap 32K -> 131,072**: RING_SLOTS, clean OOM message, YaRN factor override | todo | S | runs at 64K / 100K / 128K (kv8 or kv4); fails cleanly when VRAM is short |
| R5 | **Long-context quality check** past 32K (wikitext-2 test ~280K tokens): PPL at 32K / 64K / 100K / 128K | todo | S | numbers recorded; decide whether >32K is useful for this model |
| R6 | 4-bit K as well (full TurboQuant-style KV) | todo | M | only if R3 passes; same gates as R3 |
| R7 | **Local RLM**: REPL-held document, recursive calls over several engines with prefix cache | todo | M | beats truncation on a long-document QA set; cost measured |
| R8 | **Speculative decoding** with prompt-lookup / n-gram drafts verified by batched kernels | todo | M | greedy output identical; decode speedup on tool-output-heavy prompts |
| R9 | **Grammar masks on the GPU** inside the device-chained argmax | todo | M | JSON mode keeps device chaining; tok/s vs current constrained path |
| R10 | **Temper** self-evolving kernel harness (`docs/temper.md`, `harness` branch) | doing | L | milestone 1: gate runner + A/B bench; reproduces a known manual win; never promotes a failing change |
| R11 | Code-mode gateway (MCP tools as typed API, grammar-constrained code, sandbox) | todo | M | candidate |
| R12 | KV document files (Cartridge-like precomputed KV per document) | todo | M | candidate; builds on R1 snapshots |
| R13 | LoRA adapter support -> parametric memory (RPMem-style) | todo | L | candidate |
| R14 | Capability-enforced agent OS (CaMeL rules in the bare-metal OS / ring -1) | todo | L | candidate |
| R15 | Sleep-time memory consolidation using idle GPU time | todo | M | candidate; depends on a memory store |

## New workstream: CPU quantization, hybrid execution and autotuning

This is a separate proposed track for the user's CUDA fork and Inkling 2 Mini target. It does not change the status of existing GPU tasks or imply current Inkling support. The earlier [RTX 5060 Ti / Inkling / DFlash2 planning branch](https://github.com/aliasfoxkde/llm.asm/tree/planning/inkling-dflash2-rtx5060ti/docs) remains available as complementary model-specific research and handoff material.

- [Research: CPU quantization and hybrid CPU/GPU inference](research/2026-12-03-cpu-quant-hybrid.md)
- [Implementation plan: Inkling CPU/GPU quantization and autotuning](planning/2026-12-03-inkling-cpu-gpu-quant-autotune.md)
- [Benchmark protocol](benchmarks/README.md)

| ID | Task | Status | Size | Acceptance |
|---|---|---|---|---|
| P0 | Exact fork/model/adapter inventory and reproducible baseline | todo | S-M | pinned commits and hashes; CPU/GPU build and regression status; GGUF tensor inventory |
| P1 | CPU Q4_0 and selected mixed quantization support | todo | M-L | exporter/loader/kernel/reference tests pass; Q8 regression preserved; quality and throughput recorded |
| P2 | GPU Q4 research and supported-format contract | todo | M | isolated PTX kernel validated before loader integration; no regression to Q8/ternary |
| P3 | Optional CPU/GPU hybrid scheduling and expert residency | todo | L | repeatable end-to-end win over best single backend; bounded memory and correct output |
| P4 | First-run autotuning with persistent profiles | todo | M-L | hardware/model discovery, short calibration, cached results, dependency-aware invalidation and rollback |
| P5 | Automatic/Optimal/Custom/Expert configuration UX | todo | M | sliders express objective preferences; settings are transparent and reversible |

### New workstream sequencing

P0 -> P1 CPU correctness -> P2 GPU capability assessment -> P4 single-backend autotuning -> P3 opt-in hybrid -> P5 UI. Do not make hybrid execution or automatic quality/performance trade-offs the default before the acceptance gates pass.

## Open questions

- Is the model useful beyond 32K (R5)? If not, R7 (RLM) is the better route to long documents.
- 4-bit KV accuracy on a 1.7B ternary model is unknown; published results are on 4B-70B models.
- Harness2's local-endpoint path is undocumented; R2 may need a LiteLLM bridge as a fallback.
- Which Inkling GGUF tensor types are present in each candidate file, and which are supported by the current CPU/GPU loaders?
- Does CPU-assisted expert execution beat GPU-only execution after transfer and synchronization costs?
- Which model quantization and KV precision produce the best quality/throughput/memory Pareto point on the target system?

## Progress log

Newest first. One line per meaningful step: date, ID, what changed, commit.

- 2026-12-03 — Planning: added CPU quantization, hybrid execution, benchmark protocol and first-run autotuning workstream; implementation remains pending.
- 2026-12-01 — GPU sampling: temperature + top-p on the GPU (`sample_tp` after argmax, inside the graphs, device chaining kept), bit-exact with the CPU sampler (84/84 CLI sequences, 8/8 server replies, 200/200 kernel cases); sampled decode +22-24% (int8 KV short 287 -> 357, 2.3K ctx 251 -> 309 tok/s), within 3-5% of greedy. Found via asmcode's tok/s readout.
- 2026-11-30 — R10: promoted Temper run 20261129-215337-matmul_t2q_mma3 (vectorized-permuted-xscale-smem-loads) onto `4aa52a0`: re-judged there, class exact, matmul_t2q_glu x1.012, matmul_t2q_mma3 x1.027 (replicated x1.032), identical120 passed; test_ptx ALL PASS, regress 19/19; branch `promote/20261129-215337-matmul_t2q_mma3` (cherry-picked `72815af`).
- 2026-11-29 — R10: Temper run 6 kept its first real change: mma3 vectorized scale loads, bit-exact, x1.023 replicated (`72815af` on `temper/20261129-215337-matmul_t2q_mma3`, not promoted); near-miss x1.016 queued for composition.
- 2026-11-29 — R10: runs 4 (matvec, k=3 parallel, 12 ideas) and 5 (mma3, k=2) kept nothing; decode matvecs are near what their size allows (levers left: host-level fusion / per-shape geometry); mma3 is at 29% of int8 peak with repeatable +1-2% ideas below the margin. Harness: proposer API errors are non-attempts and halt the run.
- 2026-11-29 — R10: Temper parallel search merged (parallel agent): `--k/--mode parallel`, diverse technique angles steered by the lesson library, search frontier with near-miss expansion (`tree.json`), run budget `--max-cost`; selftest incl. parallel + frontier cases; readers-writer GPU lock, paired KL gate with SE allowance, transient CUDA retries, `temper clean` for finished runs only (`242a0c0`..`1bce0c2`).
- 2026-11-29 — R1 part 1 done (parallel agent): `SAVE`/`LOAD` KV snapshots in `--serve` for CPU and all GPU KV formats (validated header, model hash, checksum); bit-identical tokens and logits after restart; 147/147 snapshot checks, regress 19/19. 2000-token prefix: LOAD 73 ms vs prefill 218 ms (f32), 22 vs 207 ms (kv8), 41 vs 805 ms (kv16) (`7bfca7b`).
- 2026-11-29 — R2 done (parallel agent): `/v1/responses` (+ GET/DELETE stored responses, streaming events, function tools, previous_response_id, JSON formats, reasoning items) over the chat-completions core; 15 tests; Codex CLI 0.172 tool round trip works against tb17 on the GPU (`model_reasoning_effort = "minimal"`); fixed a split-`<think>` streaming leak (`6fa861a`..`64d2c12`).
- 2026-11-29 — R10: launch-geometry contract for matvec_t2q (`f70a06c`); read-only DRAM ceiling measured at 333 GB/s (needs >= 416 blocks in flight).
- 2026-11-29 — R10: Temper run 2 (matvec_t2q, 2 steps): nothing kept; 4 DRAM-efficiency ideas measured as no gain and recorded. Judge hardened: replicated kernel wins, two-estimator e2e guard, negative lessons kept.
- 2026-11-29 — R10: Temper run 1 (matvec_t2q): kept a x1.28 'win' that was a warm-L2 benchmark artifact (x1.0 from DRAM); benchmark now DRAM-resident, artifact added to the self-test, branch dropped.
- 2026-11-29 — R10: Temper milestone 1 built (`temper/`: judge with 8 gates, sandboxed proposers, replays self-test, lessons seeded from manual history).
- 2026-11-29 — planning: research notes, roadmap, practices and Temper design written (`docs/`).
- 2026-11-29 — README: tensor-core prefill numbers, test counts, new scripts (`1813bbd`).
- 2026-11-29 — GPU tensor-core prefill: mma3 per-32, fused gate/up GLU, FA2 f16 attention; pp512 ~12,200 tok/s, KL 2.5e-4 (`0da4c90`).
- 2026-11-29 — opt-in PDL build `make gpu-pdl`, ~+2% decode (`b829164`).
- 2026-11-28 — int8 KV cache `make gpu-kv8` (`6491887`).
