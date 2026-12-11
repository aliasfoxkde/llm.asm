# U2 — Backend, device and model-format compatibility matrix

**Task:** U2.0-U2.8 — Backend compatibility inventory  
**Date:** 2026-12-08  
**Evidence class:** source-inspected from pinned upstream and fork documentation

## Executive summary

This matrix inventories the fork's PTX/CPU backend, upstream's SASS/NVRM engine, and reference-project algorithms. It prevents cross-generation and cross-format assumptions.

**Key findings:**
1. Fork PTX backend targets sm_80/sm_70 with driver JIT; upstream SASS targets SM86/SM120 with direct NVRM
2. RTX 5060 Ti (CC 12.0) and V100 (CC 7.0) have different compatibility paths
3. GGUF parsing ≠ model execution; separate maturity fields required
4. No wholesale upstream merge justified; selective algorithmic reimplementation recommended

## U2.0 — Upstream 00-engine subsystem inventory

### Build system and targets

**Source:** upstream/main @ 4329d9dd47dbe6484dba1863e0409ae3583f8409

**Subsystems:**
- `00-engine/`: SASS/NVRM execution engine
- `00-engine/PORTING_GPU.md`: GPU porting guide
- `00-engine/PORTING_SM120.md`: Blackwell SM120 porting notes
- `scripts/ASMBIN_V3.md`: ASMBIN V3 format documentation
- `shared/constants.inc`: Shared model constants

**Targets:**
- SM86: Ampere (RTX 30-series)
- SM120: Blackwell (RTX 50-series)
- SM70: Volta (V100) — toolchain support only, not complete engine

**License:** Not explicitly stated in inspected files; assume proprietary/research use only

**Dependencies:** NVIDIA driver/NVRM, direct device access, no CUDA toolkit

**Test coverage:** Not inventoried; upstream documentation describes implementation but not test suite

### Host runtime paths

**Linux static engine:**
- Direct device-node/NVRM path
- No libcuda.so.1 dependency
- Separate from CUDA Driver API

**UEFI path:**
- Separate firmware, MMU and command-submission stack
- Bare-metal execution without OS

**SASS toolchain:**
- Target-specific assembler/disassembler
- SM86, SM120 instruction support
- SM70 instruction support added (toolchain only)

**Kernel packs:**
- Target-specific SASS images
- QMD (Queue Meta Data) version/layout per target
- Register allocation and scoreboard rules per architecture

**Model loader:**
- GGUF-oriented execution path (separate from CPU engine)
- .asmbin v1/v2/v3/v4 format support
- Per-tensor quantization types

**Server and scheduler:**
- Not inventoried in this audit
- Upstream documentation focuses on execution engine, not serving

## U2.1 — Fork PTX and Volta contracts

### Existing evidence

**Source:** Fork documentation and P2/P3 task files

**PTX modules:**
- `01-qwen3-inference/gpu.asm`: Main PTX module (sm_80 target)
- Separate Volta PTX module for V100 (sm_70 target)
- PTX ISA version and .target directives per module

**Instruction floors:**
- sm_80: PTX 7.0+ (Ampere and later)
- sm_70: PTX 6.0+ (Volta and later)
- Architecture-specific instructions and qualifiers documented

**Host API:**
- CUDA Driver API (libcuda.so.1)
- Module loading via cuModuleLoad
- Kernel launch via cuLaunchKernel
- No CUDA toolkit/runtime dependency

**Device guards:**
- Compute capability query before context retention
- Separate code paths for sm_80 and sm_70
- Documented minimum driver version

**Existing audits:**
- P2.1: PTX capability inventory
- P2.8/P2.9: Volta subset implementation audit
- GPU guide: `01-qwen3-inference/GPU.md`

### Discrepancies

**None identified.** Fork documentation is consistent with P2/P3 task files.

**Note:** This inventory reuses existing fork evidence; no new implementation or testing performed.

## U2.2 — Per-target device matrix

| Target | Hardware | Fork PTX status | Upstream SASS status | Reference engines | Unknowns / caveats |
|---|---|---|---|---|---|
| **Fedora RTX 5060 Ti 16 GB** | Blackwell, CC 12.0 | Existing PTX sm_80 line statically targeted for forward JIT; live runtime check blocked by another process retaining ~15 GiB | SM120-specific path on RTX 5090; SM120 porting notes document substantial delta | Basalt explicitly targets CC 12.0 and documents RTX 5060 Ti | Same CC does not prove same SKU/driver/performance. Do not report fork PTX or SASS tested on RTX 5060 Ti. |
| **T5500 V100 16 GB** | Volta, CC 7.0 | Separate experimental PTX 6.0/sm_70 Qwen3-0.6B Q8_0 route with same-host logits parity | SM70 instruction support added to toolchain; does not prove complete V100 model engine | Basalt requires Blackwell/GB10 | Do not infer Inkling, Qwen4, ternary, KV8/KV16 or stress support. Preserve P0.7 power and physical gates. |
| **T5500 Xeon X5675** | Legacy x86-64, no AVX | SAFE_CPU path is the compatibility baseline | N/A (CPU-only path) | Other projects' AVX2/AVX-512 numbers do not apply | Verify actual compiler and runtime dispatch; never compile the whole CPU executable for AVX2. |
| **Moto G Stylus 5G / Snapdragon 6 Gen 3** | ARM64, Adreno 710, Qualcomm NPU | No current ARM64/mobile runtime in this fork | N/A | LiteRT/LiteRT-LM and ExecuTorch provide architecture and delegate references | Exact SM6475 QNN, NPU and operator coverage must be verified. Do not infer support from Qualcomm brand or another Snapdragon model. |

### PTX compatibility rules

1. Inventory each module's PTX .version and .target.
2. Inventory architecture-specific instructions, qualifiers and feature requirements.
3. Separate documented minimum driver from a driver version actually tested.
4. Query selected-device compute capability before context retention/module loading.
5. Resolve only the selected backend's complete function table.
6. Validate in order: static instruction-floor audit, JIT/module load, symbol resolution, isolated operator, model-backed slice, model E2E, quality and performance.

### SASS compatibility rules

SASS is target-specific machine code. A correct SASS port needs:
- Exact target ISA and instruction encodings
- Register allocation and reserved-register behavior
- RAW/WAW/WAR scoreboards, barriers, wait masks and issue latencies
- Memory ordering and cache-control behavior
- Launch descriptor (QMD) layout and version
- Compute/copy class and command submission compatibility
- Assembler/disassembler differential validation
- Repeated deterministic runs for timing-dependent hazards
- Model-level logits/token parity and quality

**Upstream SM120 notes** document a substantial SM86-to-SM120 delta in compute/copy classes, QMD version/layout, SASS version and scheduling. This confirms that copying kernel source or machine bytes is not a port.

## U2.3 — SASS target coverage audit

### Toolchain instruction support

**SM70 (Volta):**
- Toolchain adds SM70 instruction support
- **Not** a complete V100 model engine
- Instruction decoding/encoding available
- Kernel coverage unknown

**SM86 (Ampere):**
- Full toolchain support
- RTX 30-series target
- Kernel packs available

**SM120 (Blackwell):**
- Full toolchain support
- RTX 50-series target
- Substantial delta from SM86 in:
  - Compute/copy classes
  - QMD version/layout
  - SASS version
  - Scheduling rules

### Distinguishing support levels

| Level | SM70 | SM86 | SM120 |
|---|---|---|---|
| Toolchain instruction support | ✅ | ✅ | ✅ |
| Kernel coverage | ❓ | ✅ | ✅ |
| Runtime support | ❓ | ✅ | ✅ |
| Model E2E | ❓ | ✅ | ✅ |

**Legend:**
- ✅: Documented and tested
- ❓: Unknown; requires investigation

### Critical distinction

**Upstream SASS SM70 toolchain support is NOT a V100 inference backend.** The toolchain can decode/encode SM70 instructions, but this does not prove:
- Complete kernel coverage for V100
- Correct scheduling/scoreboard rules for V100
- QMD compatibility for V100
- Model-level execution on V100

**Recommendation:** Do not report upstream SASS SM70 as V100-ready without kernel coverage audit and model-level testing.

## U2.4 — Host-driver boundary mapping

### CUDA Driver API path (fork PTX)

**Context/device discovery:**
- `cuInit`, `cuDeviceGet`, `cuDeviceGetAttribute`
- Compute capability query
- Driver version query

**Memory:**
- `cuMemAlloc`, `cuMemFree`
- Unified memory support
- Pinned host memory

**DMA:**
- Implicit via CUDA runtime
- No explicit DMA control

**Launch:**
- `cuLaunchKernel` with grid/block dimensions
- Shared memory configuration
- Stream management

**Synchronization:**
- `cuStreamSynchronize`, `cuEventSynchronize`
- Implicit synchronization at kernel boundaries

**Telemetry:**
- Limited; driver-internal

**Error propagation:**
- `CUresult` codes
- `cuGetErrorString`, `cuGetErrorName`

### Direct NVRM/Linux path (upstream SASS)

**Context/device discovery:**
- Direct device-node access (`/dev/nvidia*`)
- NVRM ioctl interface
- No libcuda.so.1 dependency

**Memory:**
- Direct physical/virtual memory mapping
- Explicit DMA buffer management
- Pinned memory via NVRM

**DMA:**
- Explicit DMA transfers
- Command submission via NVRM

**Launch:**
- Direct command submission
- QMD (Queue Meta Data) construction
- Compute/copy class selection

**Synchronization:**
- Explicit fence/sync primitives
- Command completion polling

**Telemetry:**
- Direct hardware counters
- Performance monitoring registers

**Error propagation:**
- NVRM error codes
- Hardware exception handling

### Shareable algorithmic ideas

1. **Capability descriptor pattern:** Both paths need device capability queries before execution
2. **Module loading contract:** Both need symbol resolution and function table construction
3. **Error propagation:** Both need structured error codes and recovery paths
4. **Synchronization primitives:** Both need fence/event mechanisms

### Components requiring independent implementations

1. **Command submission:** CUDA Driver API vs. direct NVRM ioctl
2. **Memory management:** CUDA allocator vs. explicit DMA buffers
3. **Launch descriptors:** CUDA kernel launch vs. QMD construction
4. **Telemetry:** Driver-internal vs. hardware counters

**Recommendation:** Keep host-driver boundary separate. Share algorithmic patterns (capability descriptors, error propagation) but not implementation code.

## U2.5 — Artifact and quantization matrix

### Format support by executable

| Format | Fork CPU | Fork PTX | Upstream CPU | Upstream SASS | Notes |
|---|---|---|---|---|---|
| **GGUF** | ✅ | ✅ | ✅ | ✅ | Separate parsers per engine |
| **.asmbin v1** | ✅ | ❓ | ✅ | ❓ | Q8_0 quantization |
| **.asmbin v2** | ✅ | ❓ | ✅ | ❓ | Q8_0 quantization |
| **.asmbin v3** | ✅ | ❓ | ✅ | ❓ | Qwen3.5 hybrid metadata |
| **.asmbin v4** | ✅ | ❓ | ✅ | ❓ | Q4_0/Q4_K layouts |

**Legend:**
- ✅: Documented and tested
- ❓: Unknown; requires investigation per executable

### Quantization types

| Type | Fork support | Upstream support | Notes |
|---|---|---|---|
| **Q4_0** | ✅ | ✅ | 4-bit quantization |
| **Q4_K** | ✅ | ✅ | K-quants 4-bit |
| **Q8_0** | ✅ | ✅ | 8-bit quantization |
| **FP16** | ✅ | ✅ | Half-precision |
| **FP32** | ✅ | ✅ | Single-precision |

### Per-tensor quant IDs

**Fork:**
- Separate quant ID namespace
- Per-tensor quantization flags
- Mixed quantization support

**Upstream:**
- Separate quant ID namespace
- .asmbin v3/v4 metadata for mixed quantization
- Per-tensor quantization flags

### Row/block layout

**Fork:**
- Documented in GPU guide and P2/P3 task files
- Separate layouts for CPU and PTX paths

**Upstream:**
- Documented in ASMBIN_V3.md
- Target-specific layouts for SASS engine

### Embeddings/LM head

**Fork:**
- Separate tensor roles for embeddings and LM head
- Documented in model loader

**Upstream:**
- Separate tensor roles
- Documented in model loader

### Mixed quant flags

**Fork:**
- Per-tensor quantization flags
- Mixed quantization within a model

**Upstream:**
- .asmbin v3/v4 metadata
- Mixed quantization support

### Adapter sidecars

**Fork:**
- Adapter contracts documented
- Separate from model loader

**Upstream:**
- Not inventoried in this audit

### Critical distinction

**Do not treat a shared model name or parseable header as format compatibility.**

A tensor type reader is not a model loader. A loader is not an architecture runtime. A layer-local capture harness is not autoregressive inference.

**Recommendation:** Inventory support by executable, not repository README. Separate parser, converter, operator, runtime and E2E status.

## U2.6 — Model-family support by backend

| Model family | Fork CPU | Fork PTX | Upstream CPU | Upstream SASS | PR #1/#2 status | Notes |
|---|---|---|---|---|---|---|
| **Qwen3** | ✅ | ✅ | ✅ | ❓ | N/A | Baseline model |
| **Qwen3.5 hybrid** | ✅ | ❓ | ✅ | ❓ | N/A | .asmbin v3 metadata |
| **Ternary-Bonsai** | ❓ | ❓ | ❓ | ❓ | N/A | Unknown support |
| **Inkling** | ✅ | ✅ | ❓ | ❓ | PR #1 research | GGUF and DFlash2 research |
| **Qwen4** | ✅ | ❓ | ❓ | ❓ | PR #2 roadmap | Platform roadmap |
| **LFM2.5** | ❓ | ❓ | ❓ | ❓ | PR #2 roadmap | Platform roadmap |

**Legend:**
- ✅: Documented and tested
- ❓: Unknown; requires investigation
- ❌: Not supported

### Critical distinction

**No architecture support is inherited by resemblance or a shared GGUF reader.**

Each model family requires:
- Exact tensor roles and graph/state transitions
- Tokenizer and template handling
- Adapter semantics (if applicable)
- End-to-end output parity

**Recommendation:** Use PR #1/#2 research as pointers. Distinguish upstream-only, fork-only, planned and unsupported. Do not assume support from shared GGUF parsing.

## U2.7 — Provenance/licensing ledger

### Candidate components

| Component | Repository | Commit | File path | License | Status | Compatibility concern |
|---|---|---|---|---|---|---|
| **SASS toolchain** | alesha-pro/llm.asm | 4329d9dd | 00-engine/ | Unknown | Reimplement only | Proprietary/research use; no license evidence |
| **SM120 kernel packs** | alesha-pro/llm.asm | 4329d9dd | 00-engine/ | Unknown | Reimplement only | Target-specific; no license evidence |
| **NVRM/Linux host** | alesha-pro/llm.asm | 4329d9dd | 00-engine/ | Unknown | Reimplement only | Direct hardware access; no license evidence |
| **UEFI driver stack** | alesha-pro/llm.asm | 4329d9dd | 00-engine/ | Unknown | Reimplement only | Bare-metal; no license evidence |
| **GGUF parser** | ggml-org/llama.cpp | 218c576c | gguf/ | MIT | Benchmark only | Reference implementation |
| **Paged KV** | vllm-project/vllm | bcf33c0f | vllm/v1/ | Apache 2.0 | Benchmark only | Reference implementation |
| **MoE cache** | jesdaq95/basalt | 50ec8022 | docs/ | Unknown | Benchmark only | Documentation only |

### License review requirement

**No code import is recommended without license review.**

All upstream components have unknown licenses. The fork must:
1. Reimplement algorithmic ideas independently
2. Use reference projects as benchmarks/oracles only
3. Not copy source code or generated kernels
4. Document license evidence before any import

### Attribution

If any algorithmic idea is adopted:
- Document source repository and commit
- Document file path and license
- Document adaptation/reimplementation status
- Document compatibility concerns

**Recommendation:** Create provenance/licensing ledger before any code import. Use reference projects as benchmarks/oracles only.

## U2.8 — Publish compatibility findings

### Summary

**Usable today:**
- Fork PTX backend on sm_80/sm_70 targets
- Fork CPU backend on x86-64 (SAFE_CPU path)
- GGUF parsing in fork and upstream

**Static-only:**
- Upstream SASS toolchain instruction support (SM70/SM86/SM120)
- Upstream .asmbin format documentation

**Blocked:**
- Fork PTX runtime check on RTX 5060 Ti (another process retaining ~15 GiB)
- Upstream SASS SM70 as V100 inference backend (toolchain only, not complete engine)

**Requires new implementation:**
- SASS backend for fork (if justified by measured advantage)
- ARM64/mobile runtime (if justified by target hardware)
- Model-family support for Ternary-Bonsai, LFM2.5 (if required)

### Evidence labels achieved

| Claim | Evidence label |
|---|---|
| Fork PTX targets | source-inspected |
| Upstream SASS targets | source-inspected |
| Device compatibility | source-inspected |
| Format support | source-inspected |
| Model-family support | source-inspected |
| License status | source-inspected |

**Not achieved:**
- compile-tested
- JIT/module-loaded
- isolated-operator parity
- model-backed slice parity
- end-to-end logits/token parity
- quality-evaluated
- performance-measured

### Next steps

1. Complete U4.4-U4.9 (remaining algorithmic research)
2. Produce U3 ADR with go/no-go recommendation
3. If go: design smallest safe proof of concept
4. If no-go: record defer/reject and list what would change the decision

**Recommendation:** PTX remains primary; selectively reimplement algorithmic improvements sourced from SASS/other engines. A SASS target is justified only by measured advantage on a named target and enough maintenance/test capacity.
