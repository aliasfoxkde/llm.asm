# llm.asm roadmap: GPU inference, model coverage, and speculative decoding

Planning doc for the existing GPU engine and the next model/runtime expansion. Engineering rules: [PRACTICES.md](PRACTICES.md). Research: [2026-11 landscape](research/2026-11-landscape.md) and [Inkling / DFlash2 research](research/2026-12-02-inkling-dflash2.md). The implementation handoff is [the RTX 5060 Ti / Inkling / DFlash2 plan](planning/2026-12-02-inkling-dflash2-rtx5060ti.md). Temper design remains on the harness branch.

Branches: `main` holds the inference engine (kernels, host, server) and this roadmap. The Temper
harness lives on the `harness` branch (`temper/`, `docs/temper.md`, lessons); its kernel wins
reach `main` only through `temper promote` plus a reviewed merge or cherry-pick.

Status: `todo` · `doing` · `done` · `blocked` · `dropped`. New model-expansion tasks are proposals until their acceptance gates pass. Update the table and the log together.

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

## Tasks

Existing engine order: R1 -> R2 -> R10 (Temper). The Inkling expansion is a separate proposed track; its dependency order is R16 -> R17 -> R18 -> R19 -> R20 -> R21, with R22 optional.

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


| R16 | **RTX 5060 Ti baseline**: reproduce target-only GPU baseline on the 16 GB Blackwell card; capture driver, clocks, thermals, VRAM, context, prompt and decode rates | todo | S | repeatable llama.cpp and current llm.asm baselines; full environment manifest; no extrapolation from the 8 GB laptop figures |
| R17 | **Inkling target/reference validation**: verify the Pi-adapted and GSQ-RCO target GGUFs, tokenizer, metadata, tensor inventory and llama.cpp compatibility; text-only first | todo | S-M | candidate files load correctly or have documented blockers; baseline logits / PPL / greedy outputs and peak VRAM recorded |
| R18 | **General GGUF ingestion and quant contract**: parse metadata, tensor types, offsets, alignment, tokenizer and architecture; support per-tensor mixed quantization | todo | M-L | parser tests; tensor inventory matches reference tools; unsupported types fail clearly; Q2_K_XL / IQ3_XXS / GSQ-RCO compatibility decided from actual type IDs |
| R19 | **Inkling-2-Mini execution backend**: implement prelude / three-pass loop core / coda, gated inter-pass messages, MoE top-8 routing, attention and convolution state | todo | L | layer-by-layer reference parity; all 48 logical layer visits and per-pass state accounted for; target-only text inference matches reference within declared tolerances |
| R20 | **DFlash2 speculative decoding**: paired draft loading, proposal path, batched target verification and acceptance telemetry | todo | L | greedy target output unchanged; sampler semantics preserved; acceptance histogram and speed measured for lengths 1..8 where supported; end-to-end win required |
| R21 | **16 GB VRAM and sm_120 optimization**: memory planner, expert residency / eviction if needed, workspace sizing, context scaling, CPU offload boundary, kernel tuning | todo | M-L | measured headroom and no OOM at declared profiles; quality gates pass; throughput / TTFT / peak memory compared against recorded baselines |
| R22 | **tinygrad kernel research (optional)**: prototype isolated ops against native PTX; no production dependency by default | todo | M | repeatable end-to-end improvement or documented decision to keep tinygrad as a standalone research harness |

Optional cleanup: drop the test-only `attn_prefill_tc` / `attn_prefill_tc8` from the embedded PTX
(smaller binary).

## Inkling expansion: decision gates

The existing GPU numbers are from Ternary-Bonsai-1.7B on an RTX 5060 Laptop GPU with 8 GB under WSL2. They are **not** RTX 5060 Ti measurements. Establish a new baseline on the target RTX 5060 Ti 16 GB / Fedora machine before comparing performance.

The current backend is not yet an Inkling runtime. Existing GPU support targets dense Qwen3-style shapes and a ternary repack path; the internal model loader is not a general GGUF implementation. Inkling's looped MoE execution and DFlash2 are substantial new capabilities, not flags to enable.

Priority decisions:
1. Establish a llama.cpp reference on the target hardware before changing kernels.
2. Inspect exact GGUF tensor-type IDs and metadata. Labels such as UD-Q2_K_XL and UD-IQ3_XXS are not substitutes for the actual per-tensor format.
3. Bring up text-only target inference first. Defer vision projector support until text parity and memory planning are stable.
4. Add DFlash2 only after the target exposes the exact hidden states required by the drafter and verifier.
5. Treat native DSpark and DFlash2 as separate algorithms. DFlash2 is the selected initial target.
6. Keep tinygrad as a sidecar research tool unless end-to-end measurements justify production use.

## Open questions

- Is the model useful beyond 32K (R5)? If not, R7 (RLM) is the better route to long documents.
- 4-bit KV accuracy on a 1.7B ternary model is unknown; published results are on 4B-70B models.
- Harness2's local-endpoint path is undocumented; R2 may need a LiteLLM bridge as a fallback.
- Do both Pi-adapted Inkling targets preserve the tokenizer, intermediate-state contract and architecture metadata expected by the available DFlash2 draft?
- Which concrete GGUF tensor types are used inside the supplied GSQ-RCO file, and are their block formats implemented here or only in llama.cpp?
- Can the 16 GB card hold the selected target quant, DFlash2 draft, loop KV / convolution states, workspaces and graph memory at useful context lengths without expert offload?
- What DFlash2 draft length gives the best end-to-end trade-off? The reference llama.cpp example uses --spec-draft-n-max 7; do not assume every proposed token will be accepted.

## Progress log

- 2026-12-02 — planning: added the RTX 5060 Ti / Inkling-2-Mini / GGUF / DFlash2 track and staged acceptance gates. No new runtime capability is claimed by this documentation change.

Newest first. One line per meaningful step: date, ID, what changed, commit.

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
- 2026-11-29 — GPU tensor-core prefill: mma3 per-32, fused gate/up GLU, FA2 f16 attention;
  pp512 ~12,200 tok/s, KL 2.5e-4 (`0da4c90`).
- 2026-11-29 — opt-in PDL build `make gpu-pdl`, ~+2% decode (`b829164`).
- 2026-11-28 — int8 KV cache `make gpu-kv8` (`6491887`).
