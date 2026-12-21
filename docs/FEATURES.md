# Features and support matrix

This is the user-facing capability index. Status describes evidence, not aspiration.

## Status definitions

- **Supported:** implemented and tested on a specified target.
- **Experimental:** implemented but limited, opt-in or incompletely validated.
- **Planned:** design exists; implementation is incomplete.
- **Blocked:** unresolved compatibility, hardware, model or external constraint.
- **Not supported:** explicitly outside the current implementation.

## Current capabilities

| Capability | Status | Scope |
|---|---|---|
| Linux x86-64 CPU inference | Supported, target-dependent | Exact ISA requirements must be checked against [hardware matrix](research/2026-12-03-heterogeneous-memory-residency.md#2-target-hardware-matrix) |
| NVIDIA PTX GPU inference | Supported on validated CC8+ targets; experimental Volta Qwen3 path; current RTX runtime unverified | Normal build requires CC8.0+; separate V100 build is validated only for Qwen3-0.6B Q8_0 at bounded contexts. P2.13i refreshed current-branch CPU/Volta parity on T5500: three UUID-pinned GPU1 runs matched 151,936 logits and measured 555.91/484.95 prompt/decode tok/s medians. Every production GPU build requires exactly one visible CUDA device before selecting ordinal 0; on T5500, pin GPU1 by UUID. Fedora RTX testing is gated by P0.10 occupancy; sustained and dual-GPU tests remain gated by P0.7. See the [GPU guide](../01-qwen3-inference/GPU.md), [current-source P2.13i report](history/2026-12-09-p2-13i-t5500-current-source-refresh.md), [generic route validation](history/2026-12-08-p2-13g-generic-gpu-route.md), and [UUID route validation](history/2026-12-08-p2-13a-gpu-uuid-route.md) |
| Q8_0 model weights | Supported for documented formats | Exporters and GPU guide |
| Qwen4-35B-A3B target workload | Planned; upstream reference works on T5500 GPU1 | The exact ISTA IQ3_XXS base and BF16 n-gram shard loaded in upstream llama.cpp and completed lock-protected OpenAI-compatible chat smokes on V100 GPU1; the established repeated server decode median is 73.88 tok/s and a fresh cold functional request returned `42` at 35.62 decode tok/s. The separate llama-bench reference remains 218.80 prompt / 32.27 decode tok/s for 512/128. Pi-Agent v2 tool calls and the CPU-only constrained pilot are separately validated. Every inference result uses upstream llama.cpp; `llm.asm` still has no Qwen4 path. The separate DFlash2 reference pairing measured 138.96 tok/s warm median versus 75.08 target-only for one prompt; Q4_0/5 diverged and sampled power reached 154.78 W. P0.7 remains open after readings above the configured 150 W limit. MTP, large PLE/Engram, hybrid attention, gated residual streams, MoE and vision still require implementation and validation. See the [current GPU1 refresh](history/2026-12-09-qwen4-ista-gpu1-current-refresh.md), [DFlash2 reference smoke](history/2026-12-09-p4-14-qwen4-dflash2-reference.md), [GPU chat smoke](history/2026-12-09-qwen4-ista-gpu1-chat-smoke.md), [repeated throughput report](history/2026-12-08-qwen4-ista-gpu1-benchmark.md), [tool-call smoke](history/2026-12-08-qwen4-ista-gpu1-pi-tool-smoke.md), and [pilot report](history/2026-12-08-p0-19b-cpu-pilot-v7-final.md). |
| Inkling IQ3_S target workload | Experimental, runtime foundation complete; no end-to-end inference | Validated CPU operator slices (P1.422-P1.442) cover attention, FFN/MoE, recurrent convolution and loop-control primitives against pinned captures. Runtime foundation (IR-01..IR-15) complete: graph order confirmed (48 visits, 3 passes), state slots bound (48 slots), GGUF catalog loader (704 tensors), tensor views (18 tests), workspace (9 tests), operator dispatch (4 tests), loop execution (11 tests), tokenizer (4 tests), decode (10 tests), CLI entry (10 tests), parity validation (5 tests), state/failure validation (36 tests). Model revision `f0da1097633dd7c2f5733e4077cff861be122245`, IQ3_S format, x86-64 CPU. Limitations: no GPU support, no production scheduler, no end-to-end generation. See [P7 tasks](tasks/phase-7-inkling-runtime-integration.md) and [runtime foundation contract](planning/2026-12-20-inkling-runtime-foundation-contract.md). |
| GGUF IQ3_S tensor decoding | Experimental, reader-only | All five actual tensors across both pinned variants pass compiled-oracle and generic-reader hash parity. No converter or runtime support |
| GGUF BF16 tensor reader | Experimental, reader-only | All 114 actual BF16 tensors across both pinned variants pass generic-reader parity against direct little-endian BF16 expansion; conversion/runtime support remains unvalidated |
| GGUF F32 tensor reader | Experimental, reader-only | All 956 actual F32 tensors across both pinned variants pass generic-reader parity against direct little-endian identity; conversion/runtime support remains unvalidated |
| GGUF Q2_0 Inkling tensors | Experimental, reader-only | All nine actual Q2_0 tensors across both pinned variants pass generic-reader parity against the pinned upstream formula; the converter still asserts Qwen3 and no Inkling runtime exists |
| Inkling model input contract | Experimental, preflight-only | Offline gate joins the pinned 704-record source-role map, two GGUF metadata checks, tokenizer/template token IDs, and EOS/EOT identities; it always keeps weight conversion and inference disabled |
| Inkling sidecar v1 | Experimental, metadata-only proposal | Separate JSON sidecar retains pinned GGUF identity, raw GGML types/layout metadata and 704 source tensor byte ranges; no payload transformation or runtime support |
| Inkling Pi LoRA adapter | Experimental, source-parity only | Pinned PEFT and vLLM exports match file hashes and all 192 tensor payloads byte-for-byte; exact training base revision is unknown and `llm.asm` adapter application is unsupported |
| GGUF IQ3_XXS tensor decoding | Experimental, reader-only | All eight actual tensors across both pinned variants pass bitwise Python/C parity and generic-reader hash parity; converter/runtime remain unvalidated |
| GGUF IQ2_XXS tensor decoding | Experimental, reader plus standalone row operator | All 12 actual tensors across both pinned variants pass bitwise Python/C and generic-reader hash parity; a baseline CPU IQ2_XXS×Q8_K row operator is validated separately, but conversion and full model runtime remain unsupported |
| CPU IQ2_XXS×Q8_K row projection | Experimental, standalone runtime-dispatched scalar/SSSE3 operator | Scalar fallback and SSSE3 NASM candidate match bitwise on synthetic widths 256/512/2304 and all 64 selected layer-4 routes on SWARMONE and T5500; noncanonical `-128` Q8_K bytes fall back safely; no-AVX audit passes. Seven warmed interleaved pairs show 92.14%/88.09% gate/up median improvement on Ryzen 7 5700U/Xeon X5675 for the fixed layer-4 slice; full Inkling runtime and generation remain unsupported |
| GGUF IQ2_XS tensor decoding | Experimental, reader-only | All eight actual tensors across both pinned variants pass bitwise Python/C and generic-reader hash parity; converter/runtime remain unvalidated |
| GGUF IQ1_S tensor decoding | Experimental, reader-only | All six actual tensors across both pinned variants pass bitwise Python/C and generic-reader hash parity; converter/runtime remain unvalidated |
| GGUF IQ2_S tensor decoding | Experimental, reader-only | All nine actual tensors across both pinned variants pass bitwise Python/C and generic-reader hash parity; converter/runtime remain unvalidated |
| GGUF IQ4_XS tensor decoding | Experimental, decoder plus standalone SIMD projection | All 47 actual tensors across both variants pass bitwise Python/C and generic-reader hash parity; layer-4 Q uses a checked IQ4_XS × Q8_K CPU path with CPUID-gated SSE4.1 and scalar fallback; T5500 projection-only microbenchmark improves 4.82×, while generic GGUF conversion and full-model runtime remain unvalidated |
| GGUF IQ4_NL tensor decoding | Experimental, reader-only | All 39 actual tensors across both pinned variants pass source-formula oracle parity and generic-reader hash parity. Converter/runtime support remains unvalidated |
| GGUF Q4_K tensor decoding | Experimental, reader-only | All 43 actual tensors across both pinned variants pass source-formula oracle parity and generic-reader hash parity. Converter/runtime support remains unvalidated |
| GGUF Q5_K tensor decoding | Experimental, reader-only | All 58 actual tensors across both pinned variants pass source-formula oracle parity and generic-reader hash parity. Converter/runtime support remains unvalidated |
| GGUF Q6_K tensor decoding | Experimental, reader-only | All 78 actual tensors across both pinned variants pass source-formula oracle parity and generic-reader hash parity. Converter/runtime support remains unvalidated |
| Standalone IQ4_NL×Q8_0 indexed expert projection | Experimental, oracle-only | Baseline-safe assembly/C route dispatcher matches pinned upstream across all 2,880 routes and 21 down-projection tensors in one fixed-prompt graph (max error `8.16e-4`); no GGUF catalog binding, complete Inkling graph or performance claim |
| Inkling IQ3_XXS×Q8_K indexed gate/up + SITU operator slice | Experimental, oracle-only | Baseline-safe C projection and SITU composition matches 192 pinned routes/221,184 activations across slots 11/29/41 (`1.91e-6` max error); no GGUF catalog binding, complete Inkling graph, or performance claim |
| Inkling gate/up → SITU → IQ4_NL down operator chain | Experimental, oracle-only | Actual layer-11 IQ3_XXS and IQ4_NL tensors process 192 routes/442,368 down outputs across slots 11/29/41; max error `2.9953e-4`; no graph loader/scheduler or full graph/performance claim |
| Inkling weighted MoE aggregation | Experimental, oracle-only | Baseline-safe C weights and reduces 192 captured routes across slots 11/29/41 in top-k selection order; all 55,296 aggregate values match capture and recurrent convolution inputs bitwise |
| Inkling gate/up → down → weighted aggregate chain | Experimental, oracle-only | Actual IQ3_XXS/SITU/IQ4_NL outputs feed C router weighting/reduction for 192 routes; aggregate max error `3.8267e-4` across slots 11/29/41; recurrent convolution not yet run on composed output |
| Inkling expert-to-recurrent-convolution CPU slice | Experimental, oracle-only | Actual layer-11 IQ3_XXS/SITU/IQ4_NL/down-weighted aggregate feeds the checked C recurrent convolution across slots 11/29/41; max scalar-reference error `2.8404e-6`, max captured `ffn_out` error `5.2744e-4`; full graph remains unsupported |
| Inkling single-command FFN branch harness | Experimental, oracle-only | Hash-pinned normalized input through actual expert C operators and recurrent state to captured `ffn_out` at slots 11/29/41; attention/loop-state integration remains open |
| Inkling loop-control C operator | Experimental, oracle-only | Baseline-safe checked F32 controller matches 36,864 captured outputs bytewise at slots 29/41; rejects non-finite/overflow without partial writes; RMS, GGUF binding, and graph execution remain unsupported |
| Inkling C control-to-FFN-normalization chain | Experimental, oracle-only | Captured later-pass control operands flow through checked C control, RMS and learned-weight operators; all 36,864 RMS and weighted values match captures bytewise at slots 29/41; FFN projection, GGUF binding, and graph scheduling remain separate |
| Inkling later-pass control-to-FFN C chain | Experimental, oracle-only | Computed control/RMS/weight output is passed directly into the IQ3_XXS→SITU→IQ4_NL→aggregate→convolution C branch at slots 29/41; 192 routes pass and captured outputs/state match existing tolerances; captured non-FFN operands and lack of GGUF loader/full layer graph remain |
| Inkling layer-4 IQ2_XXS/SITU/IQ4_NL expert FFN CPU composition | Experimental, oracle-only | Project-owned CPU operators compose all 64 selected routes and 33 expert slices; final output is bitwise exact to the pinned capture on SWARMONE Ryzen and T5500, with SiTU within `2.87e-6`; P1.440 measured 774.93 routes/s using spawn/join, and P1.441's benchmark-only six-worker persistent pool measured about 830 captured routes/s (6.12% paired slice gain across two matrices); route/graph positions are not generated tokens/s; no full runtime, production scheduler or GPU claim |
| Catalog-bound layer-11 FFN norm parameter | Experimental, oracle-only | F32 `blk.11.ffn_norm.weight` is read through the validated 704-record catalog and raw-payload reader and matches P1.226 bytes; other controller/router/state inputs remain capture-driven |
| Standalone Q4_K×Q8_K scalar row/range projection | Experimental, oracle-only | Baseline-safe assembly row operator and checked typed range API match ordered C exactly and pinned upstream within `1.39e-5` across all 22 Q4_K tensors observed in one fixed-prompt graph; no GGUF loader, Inkling graph runtime or performance claim |
| Standalone Q6_K×Q8_K scalar row/range projection | Experimental, oracle-only | Baseline-safe assembly row operator and checked typed range API match ordered C exactly and pinned upstream within `1.32e-5` across all 49 Q6_K tensors observed in one fixed-prompt graph; no GGUF loader, Inkling graph runtime or performance claim |
| Baseline-safe scalar Q8 CPU build | Experimental; compile-time `SAFE_CPU=1`, no VEX/AVX instructions | `make inference-safe` builds a separate binary; actual T5500 X5675 Qwen3-0.6B Q8 fixed-token decode and logits comparison against Fedora AVX2 are recorded; no Inkling, adapter, Q4, or task-quality claim |
| `.asmbin` v3 per-tensor descriptors | Experimental: Q8_0, Q4_0 and F32 tensors execute through descriptor-based inference; `--model-info` reports actual per-tensor precision/layout | Synthetic tied/untied and mixed/all-Q4 fixtures pass optimized AVX2 and SAFE_CPU; on pinned Qwen3, Q4 embedding + Q8 projections passes the limited BF16 screen, while all-Q4 fails |
| Q4_0 CPU inference | Experimental on AVX2 and SAFE_CPU | Pinned Qwen3 embedding-only Q4/Q8 mix is 12.1% smaller and passed the declared logit/PPL screen; all-Q4 failed. Paired CPU runs show no reliable general speed gain. Inkling remains unvalidated. |
| Dedicated ternary / 2-bit path | Supported for documented CC8+ models; Volta operators only | Isolated CC7 matvec/prefill parity passed; no Volta ternary model run |
| FP32 / FP16 / INT8 KV variants | Supported for documented CC8+ builds; experimental short-context Volta variants | Volta Qwen3 context-256 KV8/KV16 runs matched greedy tokens, but KV8 had material logit drift (max abs 1.70848, RMSE 0.40319); neither variant reduced latency. No long-context, broad quality, memory-savings or production-policy claim. See [P2.13j evidence](history/2026-12-09-p2-13j-volta-kv-variants.md) |
| OpenAI-compatible server | Supported for documented endpoints | GPU guide |
| KV snapshots | Supported for documented CPU/GPU configurations | GPU guide |
| Single-agent session coordinator | Experimental, opt-in session API | Pure session core (append-only transcript, monotonic revisions, idempotent operations, tool batching, KV-boundary tracking) plus a server adapter; 107 deterministic tests. Real-engine end-to-end workflow in [SA7.5 evidence](sessions/evidence/2026-12-11-sa7-workflow.md). Baseline-vs-optimized prompt construction is oracle-verified to emit byte-identical token IDs with 6.2x median construction speedup and 21.3x less tokenization volume in [SA8.2 evidence](sessions/evidence/2026-12-11-sa8-benchmark.md). Not production; no multi-agent or engine-protocol claim. |
| General CPU Q4_K and other formats | Planned | Q4_0 is supported experimentally through v3; additional formats require separate metadata, quality and performance gates |
| General GPU Q4 weights | Planned / unverified | P2; current guide does not document general Q4 GPU weights |
| Intel i5-13600K runtime tuning | Baseline measured; tuning pending | P1.4 recorded fixed-token P/E/mixed affinity at 1/4/8 threads; shared-host contention prevents choosing a default |
| CPU ISA inventory (`--cpu-info`) | Supported on Fedora i5-13600K | Reports CPUID and OS-enabled AVX state; P1.3 now rejects unsupported inference before optimized parsing/loading |
| Xeon X5675 CPU inference | Experimental, measured for Qwen3-0.6B Q8 and one mixed Q4/Q8 model | The standard optimized binary rejects X5675 before model load. SAFE_CPU passed no-AVX audits, Q8 parity, synthetic Q4 matrices and actual mixed-Qwen3 fixed-token runs. This does not establish Inkling, adapter, general CPU or GPU support. |
| RTX 5060 Ti 16GB | Planned target validation | CC12.0; reproduce and baseline |
| Tesla V100 16GB | Experimental for Qwen3-0.6B Q8_0 | Separate sm_70 route; same-host CPU/GPU logits parity and bounded throughput passed. No Qwen4/Inkling, ternary full-model, broad KV quality, stress or multi-GPU support claim |
| Dual-V100 execution | Planned / physically gated | T5500 power, cooling, SKU, PCIe and peer checks |
| Shared host-resident PLE/Engram table | Prototype building blocks validated; runtime planned | Canonical file-backed lookup, bounded staging, V100 read-only mapping, test-only async staging and a CPU-managed cache contract have separate bounded evidence; no inference integration, model-scale benchmark, RTX parity or GPU-resident cache |
| GPU-resident expert dispatched by CPU | Planned | GPU executes its resident weights |
| CPU/GPU concurrent expert execution | Planned, opt-in | Must beat best single-backend result at matched quality |
| First-run autotuning | Experimental, bounded Qwen3 calibration and search artifacts | P4.4 produces fixed-probe CPU/Volta captures; P4.5a adds bounded CPU thread/affinity sweeps; P4.9 adds hierarchical CPU/GPU search; P4.10 archives checksummed measurements and restores exact results after identity validation; P4.11 plans selective reuse from explicit per-test dependency snapshots. Legacy artifacts lack fine-grained snapshots, persistence remains explicit, and profiles are advisory. This is not exhaustive tuning and does not support Qwen4 or Inkling |
| Runtime configuration v1 | Experimental; Qwen3 CPU and Volta profile application validated on T5500 | Versioned schema, one-command live Qwen3 Automatic calibration/recommend/apply workflow, bounded profile runner, offline constrained Pareto Optimal selector, measured-dimension Custom preferences, reversible Expert edits, and fingerprint-bound profile bundle export/import; multi-objective Custom scoring remains open; this does not add Qwen4/Inkling support or physical GPU qualification. See the [runtime configuration guide](user-guides/runtime-configuration.md). |
| First-run calibration | Experimental, Qwen3 only | Bounded CPU/Volta probes produce a fingerprint-bound manual profile after token parity; no automatic runtime application, exhaustive search, Qwen4 or Inkling support |
| Workload profiles | Experimental, bounded Qwen3-0.6B CPU/Volta microtasks | Three-repeat chat/coding/arithmetic probes exist at context 512; two independent CPU CLI requests achieved 1.99× aggregate throughput vs serial; a 1,024-token synthetic Volta prefill at context 2,048 is recorded. Server batching, GPU concurrency, natural-text long-context, broad quality and Inkling/Qwen4 profiles remain unvalidated |
| Configuration UI/dashboard | Planned | P5 |

## Future and stretch capabilities

These are roadmap candidates, not support claims.

| Capability | Status | Acceptance boundary |
|---|---|---|
| Architecture-neutral backend, tensor and memory interfaces | Planned foundation | Explicit ownership/capability negotiation; preserve existing x86/PTX backends |
| Linux ARM64/AArch64 CPU inference | Future P6 | AArch64 baseline, NEON kernels and runtime HWCAP dispatch pass parity/benchmark gates |
| ARM dot-product / I8MM | Stretch P6 | Runtime-detected optional tiers only |
| Android NDK / arm64-v8a runtime | Stretch P6 | Native CPU inference on an actual device with physical memory accounting |
| Android local inference service | Stretch P6 | User-started foreground service, visible notification, authentication, bounded queue and safe shutdown |
| Phone as low-power local AI server | Stretch P6 | Sustained useful throughput per joule; no server-class capacity claim |
| Adreno GPU via Vulkan | Exploratory P6 | Device/driver probe, operator coverage, correctness and sustained thermal win |
| Qualcomm Hexagon / QNN | Exploratory P6 | Exact SoC, SDK and operator support verified |
| Mobile model roles | Exploratory P6 | Small quantized models, embeddings, reranking, classification and extraction within physical RAM |
| Thermal/power/energy-aware scheduling | Future | Useful completed tokens/joule with safe limits and hysteresis |
| ARM edge-node discovery/cooperative inference | Long-range stretch | Authenticated capability exchange and transfer-aware placement |
| Workstation + phone inference pool | Long-range stretch | End-to-end improvement after network and coordination costs |

## User-facing capability rule

Never advertise support more broadly than acceptance evidence. Name CPU ISA, GPU compute capability, driver, model, quantization and workload where relevant. RTX success does not imply V100 support. Generic AArch64 support does not imply Android, Adreno or Hexagon support.

## Detail

- [TASKS.md](TASKS.md) — task status
- [planning/](planning/README.md) — architecture
- [research/](research/README.md) — technical investigations
- [knowledge/baselines.md](knowledge/baselines.md) — measured baselines
- [knowledge/glossary.md](knowledge/glossary.md) — terminology
- [ARM64/Android research](research/2026-12-04-arm64-android-mobile.md)
- [P6 tasks](tasks/phase-6-arm64-android-mobile.md)

## 2026-12-06 validation note

P1.274 adds a checked scalar C state-mix operator validated against pinned Inkling later-pass CPU captures. This is an operator-level experimental capability only; Inkling full-model inference and fresh T5500 CPU/GPU baselines remain unavailable. See [P1.274 evidence](history/2026-12-06-p1-274-c-state-mix.md).

P1.275 confirms C state-mix composition reaches learned-weighted activations but does not yet meet the FFN branch bytewise input gate; projection remains gated pending source-backed arithmetic parity. See [P1.275 audit](history/2026-12-06-p1-275-state-mix-chain-audit.md).

P1.276 aligns C state-mix arithmetic with the pinned ggml scalar fallback. Exact parity against the captured SIMD execution remains unproven, so the downstream FFN input bridge remains gated. See [P1.276 research](research/2026-12-06-pinned-ggml-state-mix-arithmetic.md).

P1.277 identifies the state-mix reference capture as a one-thread native Ryzen 7 5700U AVX2/FMA run. The llm.asm scalar operator remains the portable baseline; native-path parity is pending. See [P1.277 provenance](history/2026-12-06-p1-277-capture-provenance.md).

P1.278 resolves the native capture arithmetic for the later-pass state mix: runtime-dispatched AVX2/FMA outputs and controller values match the pinned Ryzen CPU capture bitwise, and the computed values pass through the existing CPU C FFN branch. Other graph inputs remain capture-fed; full Inkling inference remains unsupported. See [P1.278 results](history/2026-12-06-p1-278-avx2-state-mix-ffn.md).

P1.279 replaces the captured learned state-mix query with a verified catalog payload; it matches bytewise and the existing CPU C FFN branch remains green. State stack, controller, routing and recurrent inputs remain capture-fed. See [P1.279 results](history/2026-12-06-p1-279-catalog-state-query.md).

P1.280 identifies the remaining loop-controller matrices and missing normalized-input/down-projection captures. The controller still consumes captured gates/message; C F32 matrix projection and full graph execution remain unsupported. See [P1.280 audit](history/2026-12-06-p1-280-controller-connector-audit.md).


## Planned P7 surfaces — not implemented

| Capability | Status | Boundary |
|---|---|---|
| Public benchmark submission and explorer | Planned | Versioned records, local runner, privacy sanitizer, trusted artifact-only validation and generated static pages |
| Product/marketing website | Planned | Claims link to exact runs; support state stays explicit |
| CSR-first browser application | Planned | UI works without backend; browser inference is a separate WASM/WebGPU provider |
| Native / Direct Host performance profile | Recommended deployment strategy | No universal speed advantage claimed; compare against portable/container/VM on matched hardware |
| Installed AI-native WebOS | Cross-project future scope | ArtCraft-WebOS owns boot/ISO/install/system services; llm.asm may be a local inference provider |

These plans add no current runtime capability. Browser inference, broad cross-vendor support and the bootable WebOS require separate implementation and acceptance evidence.
