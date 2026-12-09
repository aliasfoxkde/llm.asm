# Vulkan backend feasibility for llm.asm

**Decision:** keep CUDA/PTX as the production NVIDIA path; authorize only a bounded Vulkan feasibility spike after baseline and capability work.

## What Vulkan provides

[Vulkan](https://www.vulkan.org/) is a low-level GPU compute/graphics API with explicit device, queue, memory, descriptor and synchronization management. It is a backend API, not an LLM runtime.

The [llama.cpp Vulkan backend](https://github.com/ggml-org/llama.cpp/tree/d2640767401fd480bd939b18209b460b57a648a4/ggml/src/ggml-vulkan) is a practical reference. It compiles compute shaders through glslc into SPIR-V, probes shader/compiler extension availability, builds a backend-specific library and maintains per-operation tests. Its [operation matrix](https://github.com/ggml-org/llama.cpp/blob/d2640767401fd480bd939b18209b460b57a648a4/docs/ops.md) makes partial support visible.

[MLC-LLM](https://llm.mlc.ai/docs/get_started/introduction.html) is another reference for a shared high-level model contract with backend-specific compilation and execution, including Vulkan and WebGPU. It depends on a compiler stack and is not a small NASM shim.

Potential value:
- optional execution on AMD and Intel GPUs without a ROCm/HIP backend;
- a route toward supported Android/Adreno hardware, subject to extension and driver limits;
- shader-backed operators where Vulkan coverage is materially better than the current CUDA-only support;
- portability testing, not an assumed RTX speedup.

## Why it is not a PTX replacement

PTX and Vulkan SPIR-V have different programming and deployment contracts. A Vulkan backend would need:
- loader, instance/device selection and stable device identity;
- queue-family discovery and command-buffer lifecycle;
- descriptor sets and pipeline layouts;
- device-local/host-visible allocations, staging and memory barriers;
- fences/semaphores and queue synchronization;
- shader compilation, SPIR-V validation/reflection and pipeline cache;
- operation-specific kernels and layout conversions;
- device feature checks for subgroups, integer dot product, cooperative matrices and storage limits;
- deterministic CPU fallback and route diagnostics.

The current NASM host calls CUDA Driver API functions directly. Vulkan's C ABI can be called from NASM, but its large function-pointer API, structure layouts, descriptors and synchronization create substantial ABI risk. The feasibility spike should compare (A) a minimal audited C ABI shim behind a stable NASM-facing interface and (B) direct NASM FFI. Do not force the entire runtime into C/C++ or conceal a new host dependency.

Vulkan does not translate PTX or guarantee tensor-core-equivalent acceleration. NVIDIA, AMD and Intel drivers expose different optional features and performance. Gate actual operator support, not just API version.

## Compatibility targets

| Target | Current path | Vulkan question | Initial decision |
|---|---|---|---|
| RTX 5060 Ti / Blackwell-class | CUDA Driver + PTX, normal CC8+ path per current guide | Can SPIR-V match useful matmul/attention performance without CUDA-specific features? | CUDA remains preferred unless measurement proves a material advantage. |
| V100 / Volta | Separate limited PTX 6.0 / sm_70 Qwen3 Q8_0 route | Does the device expose the required Vulkan shader features, and can the route simplify or outperform current PTX? | Not assumed; benchmark separately. |
| AMD desktop GPU | No native GPU backend | Can Vulkan provide a practical alternative without ROCm/HIP build coupling? | Highest-value portability test if hardware is available. |
| Intel GPU | No native GPU backend | What quantized matmul, subgroup and memory features are exposed? | Secondary target; API presence is not operator support. |
| Android Adreno | Mobile is a research target; current runtime not ported | Compute support, storage limits, subgroup behavior, memory/thermal envelope and driver reliability | Future feasibility only. |

## Bounded spike

Do not begin with transformer inference. Use an isolated experimental directory/worktree and a minimal set of operators.

1. Detect loader and physical devices; record UUID/vendor/device IDs, API version, queue families, heaps and optional features.
2. Compile and dispatch a copy/fill kernel and a reduction kernel. Test synchronization and teardown.
3. Implement one small integer/FP16/BF16 dot-product or quantized row kernel with an existing validated llm.asm operator as the specification.
4. Compare outputs against the CPU reference and CUDA/PTX version using identical fixtures.
5. Record shader source and SPIR-V hashes, compiler version, device/driver, allocation sizes, latency, bandwidth and numerical error.
6. Report whether a narrow operator descriptor can support both CUDA and Vulkan without distorting the current CUDA code.

No attention kernel, Qwen3 end-to-end execution, server integration, model format or automatic backend selection is authorized until these tests pass.

## Acceptance gates

- Vulkan is fully optional at build and runtime; absence of loader/driver never affects CUDA or CPU builds.
- The CUDA/PTX binary, source, feature gates and default dispatch remain unchanged.
- Device selection uses stable vendor/device/UUID identity where available.
- Unsupported operations return a reason and use a tested fallback.
- No unmeasured staging copy or global synchronization is introduced in a hot path.
- The host ABI is documented and fuzzable; resource lifetimes and error paths are tested.
- At least one operator demonstrates repeatable benefit or enables a strategically valuable non-NVIDIA target before a larger backend is proposed.

**Recommendation:** do not implement a production Vulkan backend in the first wave. If no actual AMD/Intel/Android device is available for meaningful tests, defer or close the spike as research-only.
