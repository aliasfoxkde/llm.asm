# PTX, SASS, device and model-format compatibility research

**Captured:** 2026-12-08  
**Primary question:** can the fork benefit from the fast-moving architectural upstream and other inference systems without compromising its existing PTX/CPU correctness path?

## 1. Three-repository lineage

| Repository | Role | Relevant implementation |
|---|---|---|
| aliasfoxkde/llm.asm | Working fork | CPU inference, PTX GPU backend, OpenAI-compatible server, current CPU/GPU research |
| ryasrk/llm.asm | Immediate PTX lineage | Original PTX GPU backend, server and kernel-tuning lineage |
| alesha-pro/llm.asm | Architectural upstream | Current 00-engine SASS/NVRM, static Linux engine, UEFI and broader model runtime |

The fork's README and engineering practices describe this lineage. Preserve it in future reports and ports.

Pinned upstream head: 4329d9dd47dbe6484dba1863e0409ae3583f8409. Useful source files include:
- [00-engine porting guide](https://github.com/alesha-pro/llm.asm/blob/4329d9dd47dbe6484dba1863e0409ae3583f8409/00-engine/PORTING_GPU.md)
- [00-engine README](https://github.com/alesha-pro/llm.asm/blob/4329d9dd47dbe6484dba1863e0409/00-engine/README.md)
- [Blackwell SM120 porting notes](https://github.com/alesha-pro/llm.asm/blob/4329d9dd47dbe6484dba1863e0409/00-engine/PORTING_SM120.md)
- [ASMBIN V3 notes](https://github.com/alesha-pro/llm.asm/blob/4329d9dd47dbe6484dba1863e0409/scripts/ASMBIN_V3.md)
- [Shared model constants](https://github.com/alesha-pro/llm.asm/blob/4329d9dd47dbe6484dba1863e0409/shared/constants.inc)

## 2. Execution-stack distinction

| Concern | Fork PTX backend | Upstream 00-engine SASS backend |
|---|---|---|
| Kernel representation | Hand-written PTX | Hand-assembled GPU SASS machine code |
| Host interface | NASM host using CUDA Driver API | Direct NVIDIA driver/NVRM path; distinct Linux static and UEFI host paths |
| Compilation/loading | Driver JIT compiles PTX when module is loaded | Target-specific SASS images and target-specific driver/launch contracts |
| Runtime dependencies | NVIDIA driver and libcuda.so.1; no CUDA toolkit/runtime needed by the documented path | Linux direct device-node/NVRM path; UEFI has separate firmware, MMU and command-submission stack |
| Compatibility unit | PTX ISA version, declared virtual target, instruction requirements, installed driver JIT and runtime dispatch | Exact SASS generation, encoding, scheduling/scoreboard rules, register/QMD contract, target SKU and host command path |
| Main advantage | Intermediate ISA can cover multiple GPU generations when supported by driver/JIT | Direct control of machine encoding and instruction schedule for a known target |
| Main cost | JIT/driver constraints and less direct control of final machine code | Architecture-specific implementation and much larger verification burden |

PTX is an intermediate virtual ISA, not a promise that every PTX image is compatible with every later GPU. Declared target, PTX language version, architecture-conditional instructions/features and the installed driver's JIT support all matter. NVIDIA's Driver API can reject a PTX module because of an unsupported PTX version or missing compatible code.

SASS is target-specific machine code. A correct SASS port needs more than instruction decoding:
- exact target ISA and instruction encodings;
- register allocation and reserved-register behavior;
- RAW/WAW/WAR scoreboards, barriers, wait masks and issue latencies;
- memory ordering and cache-control behavior;
- launch descriptor (QMD) layout and version;
- compute/copy class and command submission compatibility;
- assembler/disassembler differential validation;
- repeated deterministic runs for timing-dependent hazards;
- model-level logits/token parity and quality.

Upstream's SM120 notes document a substantial SM86-to-SM120 delta in compute/copy classes, QMD version/layout, SASS version and scheduling. This confirms that copying kernel source or machine bytes is not a port.

## 3. Device compatibility matrix

| Target | Hardware | Fork status at audit | Reference-engine status | Unknowns / caveats |
|---|---|---|---|---|
| Fedora RTX 5060 Ti 16 GB | Blackwell, CC 12.0 | Existing PTX sm_80 line is statically targeted for forward JIT; live project runtime check is blocked by another process retaining about 15 GiB | Basalt explicitly targets CC 12.0 and documents RTX 5060 Ti; upstream SASS has an SM120-specific path on RTX 5090 | Same CC does not prove same SKU/driver/performance. Do not report fork PTX or SASS tested on RTX 5060 Ti. |
| T5500 V100 16 GB | Volta, CC 7.0 | Separate experimental PTX 6.0/sm_70 Qwen3-0.6B Q8_0 route with same-host logits parity | Upstream SASS toolchain adds SM70 instruction support; this does not prove a complete V100 model engine. Basalt requires Blackwell/GB10 | Do not infer Inkling, Qwen4, ternary, KV8/KV16 or stress support. Preserve P0.7 power and physical gates. |
| T5500 Xeon X5675 | Legacy x86-64, no AVX | SAFE_CPU path is the compatibility baseline | Other projects' AVX2/AVX-512 numbers do not apply | Verify actual compiler and runtime dispatch; never compile the whole CPU executable for AVX2. |
| Moto G Stylus 5G / Snapdragon 6 Gen 3 | ARM64, Adreno 710, Qualcomm NPU | No current ARM64/mobile runtime in this fork | LiteRT/LiteRT-LM and ExecuTorch provide architecture and delegate references | Exact SM6475 QNN, NPU and operator coverage must be verified. Do not infer support from Qualcomm brand or another Snapdragon model. |

### PTX rules

1. Inventory each module's PTX .version and .target.
2. Inventory architecture-specific instructions, qualifiers and feature requirements.
3. Separate documented minimum driver from a driver version actually tested.
4. Query selected-device compute capability before context retention/module loading.
5. Resolve only the selected backend's complete function table.
6. Validate in order: static instruction-floor audit, JIT/module load, symbol resolution, isolated operator, model-backed slice, model E2E, quality and performance.

The fork already uses a separate Volta PTX module and target path. Reuse the existing P2 capability and Volta audits; do not create another GPU implementation.

## 4. Model container and quantization compatibility

Do not treat a shared model name or parseable header as format compatibility.

Upstream CPU documentation describes .asmbin v1/v2 Q8_0, v3 for Qwen3.5 hybrid metadata, and v4 for selected Q4_0/Q4_K layouts. The 00-engine has a separate GGUF-oriented execution path. The SASS engine's exact supported formats must be inventoried per executable; do not infer support from the main CPU engine's feature table.

The fork's Inkling and model work has its own GGUF reader, tensor quant types, artifact metadata, model roles and adapter contracts. Use this separate matrix:

| Layer | Required evidence |
|---|---|
| GGUF metadata/tensor parser | Correct metadata, names, dimensions, offsets, type IDs and shard handling |
| Quant payload decoder | Correct block layouts, scales, minima, lookup tables and rounding |
| Converter/exporter | Correct destination representation and conversion manifest |
| Artifact loader | Version, flags, extents, checksums, model identity and tensor role validation |
| Operator support | Correct per-type row/vector/matrix operation with independent oracle |
| Architecture mapping | Every required tensor role and graph/state transition mapped |
| Tokenizer/template | Exact tokenizer, special tokens, roles, template and stop semantics |
| Adapter/sidecar | Target module IDs, ranks, scaling, tensor shapes and composition semantics |
| Runtime | Normal executable loads and executes using runtime-produced state and inputs |
| End-to-end | Prompt-to-token parity and quality on pinned artifact and target |

A tensor type reader is not a model loader. A loader is not an architecture runtime. A layer-local capture harness is not autoregressive inference.

## 5. Backend design options

A future dual-backend architecture should keep these contracts separate:
- model/artifact identity and validation;
- backend-neutral operator contract (dtype, shape, layout, aliasing, state mutation and numerical policy);
- hardware capability descriptor (device CC, driver, PTX/SASS target, operator support);
- PTX and SASS module loading/dispatch;
- per-backend tests and performance claims.

Recommended default: PTX remains primary; selectively reimplement algorithmic improvements sourced from SASS/other engines. A SASS target is justified only by measured advantage on a named target and enough maintenance/test capacity. Do not create a generic GPU framework before a second working backend exists.

## 6. Primary external sources

- NVIDIA [CUDA compute capability](https://www.nvidia.com/content/cuda/cuda-gpus.html) and [legacy GPU table](https://developer.nvidia.com/cuda/gpus/legacy).
- NVIDIA [CUDA Driver API module management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MODULE.html).
- NVIDIA [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/).
- NVIDIA [Blackwell Compatibility Guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/).
- Fork [PTX capability inventory](../../history/2026-12-04-p2-1-ptx-capability-inventory.md), [Volta subset audit](../../research/2026-12-08-volta-subset-implementation-audit.md), [GPU guide](../../../01-qwen3-inference/GPU.md).

## 7. Open questions

- Which SASS toolchain components are useful independently of NVRM/UEFI?
- Does upstream 00-engine support the exact quant and architecture variants required by this fork's selected model files?
- Is maintaining PTX and SASS worth the extra codegen, validation and hardware support matrix?
- Can selected algorithms be translated to PTX more cheaply than maintaining an additional target-specific SASS pack?
- Which LiteRT-LM / QNN features apply to the exact Snapdragon 6 Gen 3 and target Android build?
- Which upstream algorithms can be prototyped with NumPy/tinygrad and validated against llama.cpp before writing assembly?
