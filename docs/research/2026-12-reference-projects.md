# External code and research references for llm.asm

**Reviewed:** 2026-12-05  
**Policy:** Reference, inspect, benchmark and selectively adapt. Do not add dependencies or copy code until architecture fit, license, maintenance status and attribution requirements are checked.

## Priority reference projects

| Project | What to study | Relevance | Recommended use |
|---|---|---|---|
| [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm) | Upstream NASM core, current architecture direction, recent Qwen4/SASS work | Source-of-truth lineage | Diff and selectively port; do not wholesale merge |
| [ryasrk/llm.asm](https://github.com/ryasrk/llm.asm) | CUDA/PTX fork, GPU backend, test harness, server, Temper lineage | Immediate CUDA parent | Preserve and audit its implementation |
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | GGUF reader, tensor traits, quant kernels, mmap, MoE placement, speculative methods, server | Most useful portable inference oracle and format reference | Primary external correctness/performance baseline |
| [vllm-project/vllm](https://github.com/vllm-project/vllm) | PagedAttention, continuous batching, chunked prefill, prefix caching, MoE EP/EPLB, DFlash | Serving and large-scale MoE design | Extract algorithms and benchmark methodology; Python/CUDA stack is not a direct dependency |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | RadixAttention, prefix reuse, scheduling, structured outputs, speculative decoding | Agent and multi-request serving | Compare request scheduler and cache semantics |
| [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) | Attention, sampling, MoE and serving kernels | Kernel design reference | Inspect kernel tiling and dispatch; adapt concepts to PTX |
| [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) | FlashAttention 2/3/4, decode KV cache, paged cache, Hopper/Blackwell kernels | Attention IO-awareness and GPU scheduling | Reference, not mandatory dependency |
| [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass) | GEMM layouts, tiled MMA, Blackwell kernels, CuTe DSL | Tensor-core and quantized matmul | Translate tile/occupancy concepts into hand-written PTX; compare against generated kernels |
| [OpenAI Triton](https://github.com/triton-lang/triton) | Kernel expression, fusion, autotuning and reference implementations | Rapid prototype before PTX | Optional research harness; not runtime dependency |
| [tinygrad](https://github.com/tinygrad/tinygrad) | PTX backend, tensor scheduling, grouped GEMM and op prototypes | Isolated alternative kernel research | Keep as a benchmark harness unless end-to-end wins |
| [Marlin](https://github.com/IST-DASLab/marlin) | 4-bit weight-only GEMM, memory movement and scheduling | Quantized dense/MoE projection ideas | Compare kernel layouts and bandwidth strategy |
| [AWQ](https://github.com/mit-han-lab/llm-awq) | Activation-aware weight quantization, INT3/INT4, edge GPU kernels | Quantization and calibration | Study per-channel/group scaling and calibration |
| [ISTA-DASLab/GSQ](https://github.com/ISTA-DASLab/GSQ) | Gumbel-Softmax learned scalar quantization and GGUF K-quant refinement | Low-bit weight quantization | Reproduce published checkpoints and inspect quantizer/dequantizer contracts |
| [ISTA-DASLab/RCO](https://github.com/ISTA-DASLab/RCO) | Exact-budget per-tensor bit allocation and expert pruning | Mixed precision and pruning | Study allocation objective, calibration, allocation manifests and constraints |
| [z-lab/DFlash](https://github.com/z-lab/dflash) | DFlash/DFlash2 model family, block diffusion drafts | Speculative decoding | Inspect draft architecture and target compatibility; distinguish DFlash2 from DSpark |
| [llama.cpp speculative docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md) | DFlash2, DSpark, MTP, EAGLE and n-gram implementations | Reference algorithms and CLI | Pin commit and use as behavior oracle; implementations evolve quickly |
| [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) | Qwen4 recurrent core, pass mixers/workspace and T=2/T=3 sidecars | Direct Qwen4 recurrent-depth exemplar | Reproduce reference; verify exact revision, license and pass-state contract |
| [jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen) | Qwen4 loop wrapper, pass-indexed cache/state and training/evaluation tools | Runtime architecture reference | Pin commit; inspect GDN/QSA/MoE/PLE state and compare with model card |
| [SargeDev Qwen4 2X adapter](https://huggingface.co/SargeDev/Qwen4-35B-A3B-Looped-2X-adapter) | Alternate loop window and adapter modules | Adapter architecture comparison | Do not assume sidecar interoperability |
| [Closing the Loop](https://arxiv.org/abs/2610.00673) | Practical training recipes and pretrained-model conversion | Loop adapter training baseline | Reproduce recipe and compare with Qwen4-specific adaptation |
| [Training-Free Looped Transformers](https://arxiv.org/abs/2605.23872) | Damped block-reapplication wrapper | Training-free control | Test exact Qwen4 architecture; naive reapplication can regress |
| [Skip a Layer or Loop it?](https://arxiv.org/abs/2507.07996) | Per-sample test-time depth adaptation | Dynamic loop/layer policy | Inspect search overhead and state/cache implications |
| [Apple adapter workflow](https://developer.apple.com/apple-intelligence/foundation-models-adapter) | Draft training from post-adapter target checkpoint | Adapter-aligned speculator training principle | Process reference; not a llm.asm dependency |
| [vLLM Speculators](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/) | MTP, EAGLE-3, DFlash2, DSpark, XPress | Algorithm taxonomy and implementation reference | Pin exact revision and keep methods separate |
| [HNSW](https://arxiv.org/abs/1603.09320) / [DiskANN](https://www.microsoft.com/en-us/research/publication/diskann-fast-accurate-billion-point-nearest-neighbor-search-on-a-single-node/) | Graph ANN retrieval | VIVERE semantic record index | Benchmark against exact search at actual data size |
| [SmoothQuant](https://github.com/mit-han-lab/smoothquant) | Activation outlier migration and W8A8 | Mixed precision/activation quantization | Study only for compatible operators and models |
| [MLC LLM](https://github.com/mlc-ai/mlc-llm) | Model compilation and Android Adreno/Mali, Vulkan, Metal, WebGPU backends | Mobile and cross-platform deployment | Primary ARM/mobile architecture reference |
| [ExecuTorch](https://github.com/pytorch/executorch) | Android runtime, XNNPACK, Qualcomm AI Engine/QNN, Vulkan, MediaTek | Mobile CPU/NPU/GPU deployment | Validate Qualcomm/NPU feasibility and AOT flow |
| [VIVERE](https://github.com/aliasfoxkde/VIVERE) | Multi-model knowledge extraction, claims, provenance, synthesis | Engram teacher-data pipeline | Optional offline producer through a versioned export contract |

## Focused code-inspection work

### GGUF and quantization
1. Read llama.cpp GGUF metadata/tensor reader and quantization type traits.
2. Inventory all tensor quant IDs in the target model files, not only the model's marketing quant label.
3. Compare dequantization kernels against a trusted CPU reference.
4. Inspect how llama.cpp handles MoE expert tensors, mmap, partial offload and model splits.
5. Compare UD quant formats and GSQ-RCO tensor allocations with the exact GGUF type IDs; do not map names heuristically.

### MoE and memory movement
- Compare vLLM expert parallelism and expert load balancing (EPLB) for expert placement, skew measurement and per-rank weight filtering.
- Inspect FlashInfer MoE kernels for grouped GEMM, routing metadata, dispatch/combine and persistent-kernel patterns.
- Inspect llama.cpp expert offload and CPU/GPU placement for small VRAM.
- Prototype local expert prefetch and grouped expert execution before cross-node expert parallelism.

### Attention and model state
- FlashAttention decode path demonstrates that single-token attention is often KV bandwidth-bound.
- vLLM PagedAttention and FlashInfer paged KV provide cache allocation and block-table references.
- For Qwen4, study Gated DeltaNet state and QSA separately; do not force both through a conventional full-attention API.
- For LFM2.5, study short-convolution recurrent state separately from GQA KV.
- For Inkling, preserve loop-pass-specific KV/convolution state.

### Speculative decoding
- Read llama.cpp's current speculative documentation and implementations: draft model, EAGLE, MTP, DFlash, DFlash2, DSpark, n-gram cache/map/mod.
- Compare vLLM and SGLang target verification, draft batching and acceptance telemetry.
- Treat DFlash2 and DSpark as different methods.
- Build a simple exact target verifier before implementing tree speculation or overlap.

### Mobile and ARM
- MLC LLM advertises Android Adreno/Mali OpenCL, Vulkan, iOS Metal and browser WebGPU/WASM.
- ExecuTorch Android supports CPU XNNPACK, Qualcomm AI Engine Direct/QNN, Vulkan and MediaTek backend paths.
- Qualcomm QNN can access Hexagon and Adreno depending on backend, chipset, SDK and operator coverage; support must be checked for the exact Snapdragon 6 Gen 3 (SM6475) rather than inferred from flagship phone demonstrations.
- Benchmark ARM CPU first; add GPU/NPU delegates only after verifying operator coverage and correctness.
- Keep mobile as a distinct backend/packaging target, not a conditional branch scattered through PTX code.

## Papers and concepts to read

- [FlashAttention](https://arxiv.org/abs/2205.14135): IO-aware exact attention.
- [FlashAttention-2](https://tridao.me/publications/flash2/flash2.pdf): work partitioning and parallelism.
- [PagedAttention](https://arxiv.org/abs/2309.06180): KV block management.
- [AWQ](https://arxiv.org/abs/2306.00978): activation-aware weight quantization.
- [GSQ](https://arxiv.org/abs/2604.18556) and [RCO](https://arxiv.org/abs/2605.00649): learned low-bit scalar quantization and exact-budget allocation.
- [SmoothQuant](https://arxiv.org/abs/2211.10438): W8A8 quantization.
- [TurboQuant](https://arxiv.org/abs/2504.19874): rotated low-bit KV representation.
- [DFlash](https://arxiv.org/abs/2602.06036): block diffusion speculative decoding; see [z-lab/dflash](https://github.com/z-lab/dflash) and [llama.cpp speculative docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md) for DFlash2/DSpark distinctions.
- GSQ/RCO implementation references: [ISTA-DASLab/GSQ](https://github.com/ISTA-DASLab/GSQ), [ISTA-DASLab/RCO](https://github.com/ISTA-DASLab/RCO), and [ISTA-DASLab Qwen3.8-27B GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF). The exact Qwen4/Inkling target inventory still must be verified per file.

## Recurrent-depth and adapter-alignment papers

- [Reasoning with Latent Thoughts: On the Power of Looped Transformers](https://arxiv.org/abs/2502.17416): theoretical and empirical motivation for depth through recurrence and latent thought simulation.
- [Closing the Loop: Practical Training Recipes for Looped Language Models](https://arxiv.org/abs/2610.00673): controlled loop training and pretrained-model conversion recipe.
- [Training-Free Looped Transformers](https://arxiv.org/abs/2605.23872): damped recurrence wrapper; training-free comparison.
- [Skip a Layer or Loop it?](https://arxiv.org/abs/2507.07996): test-time layer-chain/depth selection.
- [Acceptance-aware speculative training](https://arxiv.org/abs/2609.24150): expected accepted length / sampling-overlap objectives.
- The supplied surveys remain useful background: [2025 speculative decoding survey](https://arxiv.org/abs/2502.19732) and [2024 speculative decoding survey](https://arxiv.org/abs/2401.07851).

## Compact latent reasoning and adaptive compute references

- [Coconut](https://arxiv.org/abs/2412.06769): continuous hidden-state reasoning without decoding every thought token.
- [CoLaR](https://arxiv.org/abs/2505.16552): variable-rate compressed latent reasoning.
- [Latent Thought Flow](https://arxiv.org/abs/2606.16222): variable-length latent trajectories with reward/cost-aware allocation.
- [SPOT](https://doi.org/10.1145/3770855.3818055): span-level pause tokens for latent reasoning compression.
- [Discrete Latent Reasoning](https://mqleet.github.io/DLR/): learned interpretable discrete latent code vocabulary.
- [Dynamics Within Latent Chain-of-Thought](https://proceedings.mlr.press/v306/li26c.html): causal interventions on latent reasoning steps.
- [Observable Patterns Are Not Explanations](https://aclanthology.org/2026.emnlp-main.83/): controls and causal tests for latent-state utilization.
- [Adaptive Computation in the LLM Era](https://www.cambridge.org/engage/api-gateway/coe/assets/orp/resource/item/6a2fa5614770e67d92f5bb0c/original/adaptive-computation-in-the-llm-era-a-unified-survey-of-routing-cascades-and-test-time-scaling.pdf): survey of routing, cascades and test-time budget allocation. Treat as a preprint, not a peer-reviewed consensus.

For these methods, record code/model availability, exact revisions, licenses, training cost, inference overhead and Qwen4 compatibility. Token compression results are not wall-clock speedup claims.

### New looped-latent and cooperative-inference references

- [LOTUS](https://arxiv.org/abs/2606.31779): looped Transformer with parallel supervision over latent blocks; mandatory related-work baseline for parallel latent reasoning.
- [LLoCoT](https://arxiv.org/abs/2610.11472): iterative latent workspace refinement with parallel latent slots; mandatory baseline for recurrent latent reasoning.
- [PaPaSpec](https://arxiv.org/abs/2611.37439): concurrent latent-conditioned drafting and target verification; mandatory prior art for speculative overlap.
- [SpecStream](https://arxiv.org/abs/2609.33184): overlaps draft work with streamed KV restoration and target-priority scheduling; relevant to long-context / memory-constrained serving.
- [VIA-SD](https://proceedings.mlr.press/v306/xian26a.html): routed slim-verifier tier within speculative decoding; compare before proposing an intermediate verifier.
- [Adaptive loop/recurrent Transformer catalogue](https://github.com/clutch-61/awesome-loop-transformers): discovery index only. Verify each primary source, publication state, code, artifact and licence before citing it as evidence.

These works constrain the novelty boundary. The candidate contribution is a joint quality-budgeted reasoning policy and phase-aware cooperative scheduler, not latent loops, parallel slots, draft/verify overlap, KV-transfer overlap or multi-tier verification in isolation.

## Expert pruning, CodeSec and domain-specialization references

- [REAP: Router-weighted Expert Activation Pruning](https://arxiv.org/abs/2510.13999) and [Cerebras implementation](https://github.com/CerebrasResearch/reap): first-order router-gated activation saliency for structural MoE expert removal.
- [HOPE: Higher-order pruning](https://arxiv.org/abs/2609.18916): pairwise expert co-contribution-aware prune selection.
- [LLM Compressor pruning guide](https://docs.vllm.ai/projects/llm-compressor/en/latest/steps/choosing-algo/): current REAP, HOPE, RAZOR and AIMER methods and composition with quantization.
- [Laying Off Experts: Domain-Conditioned Pruning](https://arxiv.org/abs/2612.01722): domain-specific saliency/pruning and out-of-domain trade-offs.
- [CodeSec-Pairs](https://huggingface.co/datasets/haaao821/CodeSec-Pairs) and [DuoSteer](https://arxiv.org/abs/2608.30025): defensive code-security evaluation and safe/correct-code steering; do not assume these were used by the Mubit checkpoint.
- [Qwen4 CodeSec-REAP review](2026-12-qwen4-codesec-reap-review.md): llm.asm-specific takeaways, risks and QX task sequence.

Treat model-specific Mubit card claims as unverified until the exact artifact/revision is inspected. Keep dataset licensing, vulnerable-example handling and defensive-use boundaries explicit.

## License and provenance checklist

Before extracting or adapting code:
1. Identify the exact repository, commit, file and license.
2. Confirm license compatibility with llm.asm's MIT distribution and any model-specific license.
3. Preserve required notices/attribution.
4. Record whether code is copied, conceptually reimplemented, or merely benchmarked.
5. Record upstream issue/PR if implementation details are undocumented.
6. Avoid copying generated kernels or model artifacts without verifying their provenance and license.
7. Keep external tools optional; do not expand the production dependency footprint without measured benefit.

## Research outcomes required

Each inspected project gets a short entry in the reference ledger:
- exact revision/date;
- subsystem/file paths inspected;
- relevant design insight;
- portability to NASM/PTX;
- license and dependency implications;
- prototype/test required;
- adopt / adapt / defer / reject decision and reason.
