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
- [SmoothQuant](https://arxiv.org/abs/2211.10438): W8A8 quantization.
- [TurboQuant](https://arxiv.org/abs/2504.19874): rotated low-bit KV representation.
- [DFlash](https://arxiv.org/abs/2602.06036): block diffusion speculative decoding; confirm exact paper/revision and DFlash2 implementation before porting.
- [GSQ-RCO model/research artifact](https://huggingface.co/): find exact publisher repository, paper and revision during Q2 quantization phase; do not rely on acronym-only references.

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
