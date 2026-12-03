# Implementation plan: RTX 5060 Ti, GGUF, Inkling-2-Mini, and DFlash2

**Date:** 2026-12-02  
**Repository:** [aliasfoxkde/llm.asm](https://github.com/aliasfoxkde/llm.asm)  
**Lineage:** [ryasrk/llm.asm](https://github.com/ryasrk/llm.asm), based on [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm)  
**Target hardware:** RTX 5060 Ti 16 GB, Fedora 44, NVIDIA driver 595.80, CUDA 13.3

## 1. Scope

Extend this existing fork as a separate model/runtime track. This plan does not claim the current engine already supports Inkling, general GGUF or DFlash2.

**Scope boundary:** this document covers target bring-up and the first DFlash2 integration (roadmap R16–R22). Parallel Chat Architecture's primary objective is one logical generation stream using cooperative workers—not independent concurrent sessions. Its work graph, worker autotuning, optional multi-session serving, RTK-inspired context efficiency, adaptive speculation, VIVERE capture, LoRA routing and OMP harness bundle live in the [Parallel Chat research](../research/2026-12-parallel-chat-architecture.md) and [implementation plan](2026-12-parallel-chat-architecture.md). Complete target bring-up before attempting these higher-level integrations.

Preserve the working NASM host, CUDA Driver API, handwritten PTX, existing KV variants, current internal model format, CPU paths, bare-metal OS, trainer, server and test suite. Prefer a separate architecture backend / execution mode over Inkling-specific conditionals throughout the existing dense Qwen3 path.

### Target candidates

1. metazero/Inkling-2-Mini-pi-adapted-GGUF: start with UD-Q2_K_XL, then UD-IQ3_XXS.
2. metazero/Inkling-2-Mini-pi-adapted-GSQ-RCO-GGUF: test IQ3_XXS.

Before implementation, freeze exact revisions and record file hashes, GGUF version, architecture metadata, tokenizer, tensor names/shapes/offsets, and actual per-tensor quant IDs. Do not infer storage format from a quant label.

### Draft

Use the published Inkling DFlash2 draft package. Start Q8_0 as the reference draft; test Q6_K / Q5_K_M / Q4_K_M as explicit trade-offs. The draft is paired with the target, not a standalone model. Native DSpark is not the same algorithm; DFlash2 is the selected first implementation.


## External RTX 5060 Ti reference to reproduce

The Pi-adapted Inkling model card reports a five-prompt llama.cpp benchmark on RTX 5060 Ti 16 GB / sm_120a with target UD-IQ3_XXS, Q8_0 KV, temperature 0, seed 42 and high reasoning effort: target-only 58.4 tok/s, DSpark Q8_0 n-max 3 at 84.9 tok/s, and DFlash2 Q8_0 n-max 7 at 87.9 tok/s (1.51×; 40.7% acceptance, about 2.85 accepted tokens/round). Best per-task was 121.3 tok/s, not the mean. See the [model card](https://huggingface.co/metazero/Inkling-2-Mini-pi-adapted-GGUF) and expanded [research note](../research/2026-12-02-inkling-dflash2.md#8-owner-selected-pi-adapted-model-variants-and-the-5060-ti-benchmark).

This materially improves the reference baseline: R16 should reproduce the exact five-prompt setup and also run a broader held-out corpus. It remains an upstream llama.cpp result—not an llm.asm result or a general performance guarantee. Add the owner-selected Pi-spliced GSQ-RCO IQ3_S variant to the same OMP/hardware head-to-head; compare task success, tool calls, total tokens and wall time in addition to decode tok/s.

## 2. Current gap

The existing GPU guide describes dense Qwen3-like models with fixed shape constraints and a special ternary repack path. The primary model input is the internal model container. The GGUF Q2 converter is for the ternary workflow, not general GGUF tensor types.

Inkling adds:
- prelude → repeated loop core → coda scheduling;
- per-pass attention KV and convolution state;
- gated inter-pass message reads;
- routed MoE experts and top-8 dispatch;
- local/full attention patterns, relative bias, gate and sink behavior;
- exact tokenizer / vocabulary behavior;
- DFlash2 draft load, proposal generation and target-side verification.

Do not treat head_dim 128 as sufficient compatibility. It is one shared tensor dimension, not an architecture implementation.

## 3. Proposed runtime shape

~~~text
GGUF target + DFlash2 draft
            |
            v
GGUF metadata and tensor directory parser
  - architecture / tokenizer / tensor validation
  - per-tensor quant descriptors
  - safe mmap or host staging
            |
            v
Inkling executor
  - prelude: layers 0..5
  - loop core: layers 6..17 x 3
      - gated inter-pass reads
      - KV state keyed by (layer, pass, sequence)
      - conv state keyed by (layer, pass, sequence)
      - MoE router + top-8 experts
  - coda: layers 18..23
            |
            +--------------------------+
            |                          |
            v                          v
      DFlash2 proposer            Target verifier
      proposal block              batched target forward
      configurable length         accept / reject
      draft telemetry              target sampler semantics
            |                          |
            +-------------+------------+
                          v
                 accepted target tokens
                          |
                          v
                  CLI / server / telemetry
~~~

This is a logical architecture only. Derive the concrete API after inspecting the DFlash2 checkpoint and current llama.cpp implementation. Do not guess intermediate layer IDs.

## 4. Implementation phases

### Phase 0 — Hardware and engine baseline

Reproduce the published Pi-adapted 5060 Ti llama.cpp reference before establishing the llm.asm comparison. Use target-only and supported DFlash2 modes. Keep OMP coding-task quality/token metrics separate from raw decode throughput.

Deliver:
- hardware manifest: GPU, PCI ID, compute capability, VRAM, driver, kernel, Fedora version, clocks, power limit and thermals;
- current fork build, PTX test and full regression results;
- llama.cpp commit/build containing Inkling DFlash2 support (the Pi-adapted model card reports commit 945245276; verify the exact supported revision locally);
- standard benchmark output format.

Run nvidia-smi -q, make gpu, make gpu-test, architecture tests and regressions. Save commands, stdout/stderr, model hash, context, prompt and output lengths, clocks and temperature.

**Gate:** current engine and reference are reproducible on this machine. Do not reuse 8 GB RTX 5060 Laptop / WSL2 numbers as 5060 Ti results.

### Phase 1 — Validate target and draft outside this runtime

Deliver a manifest per GGUF: repository revision, filename, bytes, SHA-256, GGUF version, metadata, tensor type histogram and tensor count. Run each target alone, then with the DFlash2 draft. Keep it text-only; do not load the vision projector yet.

Test matrix:
- Pi-adapted UD-Q2_K_XL;
- Pi-adapted UD-IQ3_XXS;
- GSQ-RCO IQ3_XXS;
- BF16/Q8_0 draft reference if memory permits;
- Q6_K / Q5_K_M / Q4_K_M draft alternatives;
- begin at 2K / 4K context and extend only when measured memory permits.

**Gate:** at least one target/draft pair has correct target outputs, stable nonzero draft acceptance and a viable VRAM profile. Stop if tokenizer or intermediate-state contracts differ from what the drafter expects.

### Phase 2 — GGUF ingestion

Deliver:
- architecture-aware metadata parser;
- tensor directory parser with bounds / alignment / size validation;
- per-tensor descriptor: quant ID, block geometry, bytes per block, scales / zero-points and alignment;
- vocabulary / tokenizer and special-token contract;
- explicit unsupported-type diagnostics.

Decide between direct GGUF mmap and deterministic conversion to a versioned internal format. Preserve original quant blocks where practical. Handle tied/shared tensors, experts, sharded files and alignment.

Do not convert everything to Q8_0 as the long-term solution. Do not equate UD-Q2_K_XL, UD-IQ3_XXS or GSQ-RCO with a single tensor kernel type. Do not assume the ternary 2-bit path supports ordinary Q2_K or IQ3_XXS.

**Gate:** parser tests cover all required target tensors, reject malformed/unsupported files, and a CPU reference dequantizer validates block semantics.

### Phase 3 — Inkling execution

Implement text-only first:
1. Prelude, layers 0–5.
2. Loop core, layers 6–17, exactly three passes.
3. State identities include layer, pass and sequence; KV and convolution state must not alias across passes or sessions.
4. Gated inter-pass message reads at the correct sublayers.
5. Coda, layers 18–23.
6. MoE router, top-8 selection, expert dispatch and weighted combine.
7. Local/full attention, relative bias, attention gate/sink and required convolution modules.
8. Output vocabulary, logits and sampling.

**Gate:** compare intermediate activations against a trusted reference at prelude, each loop pass and coda. Verify cache/state updates over multiple tokens and session isolation. Greedy target outputs must match the reference within declared quantization/numerical tolerance.

### Phase 4 — DFlash2

Start only after Phase 3 exposes a correct target forward pass and the required intermediate states.

Subtasks:
- inspect draft config and tensor names; document target/draft pairing;
- load draft weights independently from target weights and quant types;
- expose the exact target intermediate features used by DFlash2;
- implement configurable proposal length and batched target verification;
- preserve greedy, temperature, top-p and seed semantics of the target;
- report proposed tokens, accepted tokens, rejection position, draft time, verify time and fallback reason;
- add adaptive draft length only after fixed-length correctness.

The reference llama.cpp example uses --spec-type draft-dflash2 and --spec-draft-n-max 7. Test lengths 1 through the supported maximum (up to 8 if the implementation permits). Start with Q8_0 draft, then compare smaller quants.

**Gate:**
- greedy output identical to target-only on golden prompts;
- sampling follows the target distribution;
- no session / KV state leaks;
- measure acceptance by position, accepted tokens per step, TTFT, prompt / decode tok/s, latency and peak VRAM;
- speculative mode is opt-in until a repeatable end-to-end win exists. Proposed release bar: at least 1.15x median decode improvement on representative prompts without quality or stability regression.

### Phase 5 — 16 GB memory and sm_120 optimization

Instrument separately:
- target weights (embedding, dense blocks, experts, output);
- draft weights and buffers;
- pass-indexed KV and convolution state;
- prefill activations / temporary tensors;
- CUDA graphs, scratch and allocator reserve;
- vision tower / projector (later);
- desktop and driver headroom.

Consider hot expert residency with cold expert paging to host RAM, async transfer/prefetch, pinned staging, workspace reuse between loop passes, quantized KV only after quality baselines, and CPU offload of vision components for text-only serving.

**Gate:** every profile states context, slots, target/draft quant, weight placement, peak VRAM, host RAM, prompt/decode throughput, TTFT and quality. OOM must fail cleanly.

### Phase 6 — tinygrad experiments (optional)

Keep separate. Use the documented NV PTX runtime to prototype one operation at a time: grouped expert GEMM, quant block decode, attention fragment or state transform. Compare against current PTX using identical data and end-to-end model measurements.

**Gate:** adopt only if repeatably faster end-to-end, correct and worth the extra dependency/interop complexity. Otherwise keep as research.

## 5. Benchmark and correctness contract

Record for every run:
- repo commit, build flags, kernel hash and llama.cpp commit;
- model repository/revision, file hashes, target quant and draft quant;
- GPU, compute capability, VRAM, driver, OS, clocks, thermals and power state;
- context, prompt/output tokens, slot count and sampling;
- cold load, TTFT, prompt tok/s, decode tok/s and end-to-end tok/s;
- peak/steady VRAM, host RAM, KV/conv bytes and workspace;
- draft proposal count, acceptance histogram, accepted tokens, draft time and verify time;
- greedy parity, logits / KL / PPL and representative coding / reasoning / tool-use tasks.

Use interleaved A/B runs on an idle, thermally stable GPU; compare medians and retain raw outputs. Follow docs/PRACTICES.md: one GPU job at a time, freeze binaries for long evaluation, and keep accuracy claims reproducible.

## 6. Coding-agent execution order

1. Read this plan, [research note](../research/2026-12-02-inkling-dflash2.md), [GPU guide](../../01-qwen3-inference/GPU.md) and [engineering practices](../PRACTICES.md).
2. Run existing tests and capture a no-change baseline.
3. Produce the exact target/draft GGUF manifest and external llama.cpp baseline.
4. Write architecture/tensor contract before model kernels.
5. Implement GGUF parser and CPU dequant/reference checks.
6. Implement Inkling text-only target and layer-level parity.
7. Integrate DFlash2, acceptance telemetry and optimization.
8. Add multimodal projector only after text support.
9. Update roadmap with measured status, failed experiments and commits. Code presence alone is not a completed task.

## 7. First-milestone non-goals

- No replacement of existing Qwen3 / Ternary-Bonsai path.
- No port of every GGUF type before target tensor inventory.
- No claim of 1M context on 16 GB.
- No tinygrad production dependency requirement.
- No multimodal support in the first milestone.
- No DSpark implementation in the first milestone.
- No speed claim based only on draft length or isolated kernel timing.

## 8. Definition of first usable milestone

The fork can load one owner-selected target GGUF, run text-only inference on the RTX 5060 Ti with a documented memory profile, load a compatible DFlash2 draft, measure nonzero acceptance, preserve target semantics through verification, demonstrate repeatable end-to-end speedup, and expose the result through CLI or server without regressions to existing models.
