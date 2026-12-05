# llm.asm roadmap: GPU inference, model coverage, and speculative decoding

Planning doc for the existing GPU engine and the next model/runtime expansion. Engineering rules: [PRACTICES.md](PRACTICES.md). Research: [2026-11 landscape](research/2026-11-landscape.md) and [Inkling / DFlash2 research](research/2026-12-02-inkling-dflash2.md). The implementation handoffs are [the RTX 5060 Ti / Inkling / DFlash2 plan](planning/2026-12-02-inkling-dflash2-rtx5060ti.md) and [the Parallel Chat Architecture plan](planning/2026-12-parallel-chat-architecture.md). Research: [Parallel Chat Architecture and token efficiency](research/2026-12-parallel-chat-architecture.md). Temper design remains on the harness branch.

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

Existing engine order: R1 -> R2 -> R10 (Temper). The Inkling expansion is a separate proposed track; its dependency order is R16 -> R17 -> R18 -> R19 -> R20 -> R21, with R22 optional. Parallel Chat Architecture follows R23 -> R24 -> R25 -> R26 -> R27 -> R28 -> R29 -> R35 -> R36 -> R30 -> R31 -> R33 -> R37; R32 is optional independent multi-session serving, and R34 connects the work to Temper. R35/R36 depend on a working target executor and telemetry; they take priority over adapter specialization and multi-session scaling.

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
| R23 | **Cooperative single-stream telemetry/replay**: capture per-round draft/verify/sync/cache timing, cooperative worker count, CPU threads, GPU streams, accepted positions and context; keep independent session concurrency separate | todo | M | reproducible traces distinguish cooperative workers from independent request sessions |
| R24 | **Turnkey serving and admission modes**: one-command server, default one logical generation request using cooperative internal workers, FIFO queue for additional requests; independent multi-session knob | todo | M | default API works out of the box; request admission is separate from worker parallelism |
| R25 | **Safe context-efficiency middleware**: RTK-inspired deterministic compaction for recognized tool/command outputs, raw fallback and provenance | todo | M | token savings measured with actual tokenizer; semantic/task correctness preserved; no arbitrary prompt rewriting |
| R26 | **Context-aware speculation controller**: prompt/current-context buckets, per-position acceptance, calibrated draft temperature, adaptive draft length | todo | M-L | beats best fixed policy on held-out single-stream throughput; exact target semantics preserved |
| R27 | **Advanced verification**: block/tree candidates, bounded best-first verification, candidate correlation and two-level screening research | todo | L | more committed tokens per wall-clock time; exact target verification remains final authority |
| R28 | **Concurrent drafting and verification**: PaPaSpec-style prefix/depth-causal latent conditioning and execution overlap | todo | L | repeatable single-stream speedup; no state races; sequential fallback remains |
| R29 | **KV sharing/reuse research**: shared cache manager vs actual tensor reuse, H-Spec-style target KV reuse and selective cache strategies | todo | L | compatibility contract documented; lower memory/overhead and end-to-end benefit demonstrated |
| R30 | **VIVERE speculator feature capture**: token-aligned hidden states/logits, target quantization metadata, provenance and dataset export | todo | M-L | real target-backed extraction receipts; reproducible held-out training data; full-fidelity features retained |
| R31 | **LoRA speculator training and routing**: universal target-specific adapter first; domain/reasoning specialists and OpenCodifier/JEV routing prior only when justified | todo | L | adapter improves held-out committed tok/s; general fallback; safe request-boundary selection |
| R32 | **Multi-session serving**: explicit N-session mode, continuous batching/admission control and fairness/latency reporting | todo | M-L | 1/2/4/8/16-session matrix where VRAM allows; aggregate and per-session results; default single-session path unaffected |
| R33 | **Heterogeneous CPU/GPU scheduling**: preprocessing, tokenizer, compaction, expert staging/offload and independent work overlap | todo | M-L | measured end-to-end gain or justified capacity improvement; no assumed benefit from CPU offload |
| R34 | **Temper optimization for serving/speculation**: search controller, cache, verifier, scheduler and kernel choices behind correctness/performance gates | todo | L | repeatable whole-request or decode gain; negative results retained; human promotion gate |
| R35 | **Cooperative single-stream work graph**: partition dependency-safe tensor tiles, attention blocks, Inkling top-8 expert branches, staging and speculative verification across cooperating workers, with one canonical target state/token commit path | todo | L | exact greedy parity and correct sampling; repeated end-to-end one-request gain over serial reference; no cache/state races |
| R36 | **Cooperative worker auto-tuning**: sweep internal worker counts and select CPU/GPU scheduling from model/hardware/kernel telemetry | todo | M-L | 1/2/4/8/12/16/24/32/40/48 sweep where supported; selected profile beats or matches best manual profile on held-out prompts; tail latency and thermals recorded |
| R37 | **Packaged OMP coding harness**: pin oh-my-pi, ship curated skills/tools/hooks/OpenCodifier profile and validated Pi-adapted Inkling model profiles | todo | M-L | clean-install real coding task succeeds against supported provider/local API; model/harness task quality, tokens, calls and wall time are measured; licensing and trust boundaries documented |



## Parallel Chat Architecture: cooperative single-stream execution

The primary objective is **maximum exact committed target tokens/sec for one logical generation stream**. Parallel Chat means multiple cooperating workers divide dependency-safe work within one request; it does not mean multiple independent user requests. Maintain one canonical target state/KV lineage and one ordered output commit stream. Workers may parallelize tensor tiles, attention blocks, MoE expert branches, staging and speculative candidate verification, but must not generate separate prose continuations and concatenate them.

The default server admits one logical request at a time and queues additional independent requests, while using auto-tuned cooperative CPU/GPU workers internally. CPU thread count, cooperative worker width, GPU streams and `max_concurrent_sessions` are separate controls. Optional multi-session serving is a distinct later mode. Report aggregate throughput, per-session throughput, queue time, TTFT, tail latency, fairness and VRAM separately.

The turnkey product target is one documented launch command, OpenAI-compatible `/v1/chat/completions` and `/v1/responses`, health/readiness, runtime status and telemetry. Keep existing endpoint implementations; extend and standardize rather than duplicate them.

RTK-inspired context compaction is an input/prefill optimization, not a decode-speed multiplier. Begin with deterministic, auditable filters for known tool outputs; preserve raw results and exact errors; do not rewrite arbitrary prompts. Verify RTK component licensing before reuse or linking.

The owner-proposed 50 tok/s × 16 cooperative workers × 50% efficiency = 400 tok/s is arithmetic under an assumption, not a forecast. It is a single-stream hypothesis and requires a task graph with enough independent work plus available shared hardware capacity. The Pi-adapted Inkling GGUF card reports a 5060 Ti / llama.cpp five-prompt reference of 58.4 tok/s target-only, 84.9 DSpark and 87.9 DFlash2 (1.51×); reproduce it before comparing llm.asm. An accepted draft length of six is not a 6× speedup. See the updated research and plan. See [research](research/2026-12-parallel-chat-architecture.md) and [implementation plan](planning/2026-12-parallel-chat-architecture.md).

Optional cleanup: drop the test-only `attn_prefill_tc` / `attn_prefill_tc8` from the embedded PTX
(smaller binary).

## Inkling expansion: decision gates

The existing llm.asm GPU numbers are from Ternary-Bonsai-1.7B on an RTX 5060 Laptop GPU with 8 GB under WSL2; they are **not** Inkling measurements. An external llama.cpp Pi-adapted Inkling benchmark now exists for an RTX 5060 Ti 16 GB, but it has only five prompts and is not an llm.asm result. Reproduce that reference on Fedora before measuring llm.asm.

The current backend is not yet an Inkling runtime. Existing GPU support targets dense Qwen3-style shapes and a ternary repack path; the internal model loader is not a general GGUF implementation. Inkling's looped MoE execution and DFlash2 are substantial new capabilities, not flags to enable.

Priority decisions:
1. Establish a llama.cpp reference on the target hardware before changing kernels.
2. Inspect exact GGUF tensor-type IDs and metadata. Labels such as UD-Q2_K_XL and UD-IQ3_XXS are not substitutes for the actual per-tensor format.
3. Bring up text-only target inference first. Defer vision projector support until text parity and memory planning are stable.
4. Add DFlash2 only after the target exposes the exact hidden states required by the drafter and verifier.
5. Treat native DSpark and DFlash2 as separate algorithms. DFlash2 is the selected initial target.
6. Keep tinygrad as a sidecar research tool unless end-to-end measurements justify production use.

## Open questions
## Parallel Chat open questions

- Can llm.asm reproduce the published 58.4 tok/s target-only and 87.9 tok/s DFlash2 Pi-adapted reference on the exact 5060 Ti configuration?
- Which Inkling work is actually parallelizable within one logical token step (tensor tiles, top-8 MoE experts, attention, staging), and which parts remain dependency-serial?
- Which server engine/session pool semantics already support a default one-active-session queue, and what is the smallest compatible CLI/config change?
- Does context-aware acceptance predict held-out draft performance beyond domain and target entropy?
- Which RTK filters/pipeline components can be used as an optional external tool without adding prohibited licensing obligations?
- Which candidate verifier (linear block, tree, best-first, two-level) gives the best single-stream end-to-end result on this hardware?
- Can PaPaSpec-style overlap hide drafter latency on the target GPU when only one request is active?
- Does target KV reuse provide a real benefit for the actual Inkling DFlash2 feature contract?
- Does VIVERE extraction capture exact per-token states needed for training, and which current extraction limitations must be fixed first?
- Do OpenCodifier/JEV labels improve adapter routing compared with simple heuristics and general-adapter fallback?


- Is the model useful beyond 32K (R5)? If not, R7 (RLM) is the better route to long documents.
- 4-bit KV accuracy on a 1.7B ternary model is unknown; published results are on 4B-70B models.
- Harness2's local-endpoint path is undocumented; R2 may need a LiteLLM bridge as a fallback.
- Do both Pi-adapted Inkling targets preserve the tokenizer, intermediate-state contract and architecture metadata expected by the available DFlash2 draft?
- Which concrete GGUF tensor types are used inside the supplied GSQ-RCO file, and are their block formats implemented here or only in llama.cpp?
- Can the 16 GB card hold the selected target quant, DFlash2 draft, loop KV / convolution states, workspaces and graph memory at useful context lengths without expert offload?
- What DFlash2 draft length gives the best end-to-end trade-off? The reference llama.cpp example uses --spec-draft-n-max 7; do not assume every proposed token will be accepted.

## Progress log

- 2026-12-03 — planning: clarified Parallel Chat as cooperative workers for one logical token stream (not independent sessions), added R35–R37 work graph/auto-tuning/OMP package tasks, and incorporated the published five-prompt RTX 5060 Ti Pi-adapted Inkling llama.cpp reference. These are external measurements, not llm.asm results.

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


---

## Consolidated platform program (2026-12-05)

The detailed multi-model, Engram, VIVERE, LFM2.5, ARM/mobile and multi-device roadmap is maintained in [the platform architecture roadmap](planning/2026-12-platform-architecture-roadmap.md). Atomic work is tracked in [the atomic task register](planning/2026-12-atomic-task-register.md). The [repository audit](audits/2026-12-05-repository-state-audit.md) records the actual capability boundary and benchmark provenance at the time of inspection.

New task groups use P/Q/L/E/S/M/D prefixes to avoid colliding with existing R1–R37 IDs. All new tasks start as proposals/todo; update status only with acceptance evidence. Keep the existing R1–R37 plan and progress log intact.

- 2026-12-05 — consolidated model/Engram/VIVERE/LFM/mobile/reference-project planning branch created from the existing Inkling/Parallel Chat planning branch; documentation-only, no runtime or benchmark claims added.
