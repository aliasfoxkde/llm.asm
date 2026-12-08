# Volta inference subset: source and compatibility audit

**Date:** 2026-12-08  
**Status:** source audit and design boundary; no inference kernel changed.  
**Task:** P2.8.  
**Question:** What is the smallest defensible path from the current CC8.0 GPU backend toward a V100 CC7.0 inference subset?

## Findings

1. The current normal module is one concatenated PTX image with `.version 8.0` and `.target sm_80`. Every entry inherits that target, even when the instructions in one entry could execute on Volta. The V100 cannot JIT this image; ordinal selection cannot change that. The host now rejects CC<8.0 before context retention/module load. See the [capability inventory](../knowledge/gpu-kernel-capability.md) and [route audit](../history/2026-12-08-gpu-route-audit.md).
2. The host expects one complete `fn_names` table and resolves every handle during initialization. A Volta image cannot simply omit a few incompatible kernels while reusing the existing host object; the selected backend needs an architecture-specific entry table and deliberate fallbacks.
3. Candidate Volta-safe routes identified in the existing matrix include scalar/vector FP32 decode and reduction kernels and the ternary `matvec_t2q` `dp4a` implementation (instruction floor CC6.1). The current ternary fast path can instead select `matmul_t2q_mma3` / integer MMA using `ldmatrix` (documented floor CC7.5), while quantized FP16 attention entries use `m16n8k16` MMA (CC8.0). These newer entries cannot be copied into a CC7.0 PTX module. The Q8/T2 decision points in `gpu.asm` need explicit Volta fallbacks.
4. The P2.7 smoke proved the installed Driver API can JIT PTX 6.0 targeted at `sm_70` and execute a bounded kernel on physical GPU1. It does not establish compatibility of any production entry. Each reused entry still needs isolated assembly/JIT, shape coverage, and a separate numeric oracle.
5. The current model runtime is Qwen3-oriented and assumes its `.asmbin` format and fixed dimension contracts. It has no Qwen4-35B-A3B loader, adapter path, or Inkling2Loop. A CC7 backend would first support only the model/format already accepted by the current runtime; it cannot satisfy the Qwen4 target by itself.

## Recommended module boundary

- Preserve the existing `sm_80` module and entry table unchanged for compatible GPUs.
- Add an explicitly separate CC7 module manifest: PTX ISA/toolchain floor, module target, exported symbols, each operation's instruction floor, input/output contract, fallback, and oracle. Do not lower `.target` by string replacement or include an entry whose instructions require CC7.5/8.0.
- Select the backend after querying selected-device capability but before retaining a context or loading a module. Resolve only that backend's function table; fail with the device and requested backend when an operation has no supported implementation.
- Initially disable Volta Tensor Core attention and the CC7.5 integer-MMA/`ldmatrix` path. Prefer the existing DP4A ternary matvec and non-Tensor-Core attention route where source and numerical tests confirm compatibility. Use separate Volta implementations only when profiling a model-backed workload shows the fallback is a bottleneck.
- Validate in order: static PTX instruction-floor audit; Driver API JIT smoke; deterministic synthetic parity for one operator; model-row parity against CPU/upstream; a small Qwen3 end-to-end run on GPU1 under the existing cap; then repeatable throughput and output-quality comparison. No multi-GPU, hybrid, or sustained load is part of this subset.

## Source and references

- Repository [PTX capability matrix](../knowledge/gpu-kernel-capability.md) lists the 30 entries, host launches and minimum instruction features.
- Repository [P2.7 V100 smoke](../history/2026-12-08-p2-7-volta-smoke.md) records the one-operation CC7.0 JIT/launch pass.
- NVIDIA [Volta Compatibility Guide](https://docs.nvidia.com/cuda/volta-compatibility-guide/) describes architecture-specific cubin/PTX selection and compatibility.
- NVIDIA [PTX ISA reference](https://docs.nvidia.com/cuda/parallel-thread-execution/) documents target requirements for `dp4a`, `mma.sync`, and `ldmatrix`.
- NVIDIA [V100 datasheet](https://images.nvidia.com/content/technologies/volta/pdf/tesla-volta-v100-datasheet-letter-fnl-web.pdf) identifies the SXM2 module's 300 W maximum and passive thermal solution; this remains relevant to load scope.
- NVIDIA [CUDA environment variables](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html) defines visible-device filtering and order; tests continue to select GPU1 with `CUDA_VISIBLE_DEVICES=1`.

## Limits and next validation

This is an architecture boundary, not a V100 support claim. The canonical DP4A ternary matvec has since passed an isolated CC7.0 independent-oracle test on GPU1; see the [P2.8 result](../history/2026-12-08-p2-8-volta-matvec.md). The next code item is architecture-selected host module/function resolution with tests proving that unavailable operations are rejected without resolving CC7.5/8.0 entries. Model-backed Qwen3 row parity and end-to-end runtime remain later gates. Any project GPU run stays on physical GPU1 with the 150 W limit unchanged. GPU0, sustained stress and dual-GPU work stay out of scope.
