# Volta inference subset: source and compatibility audit

**Date:** 2026-12-08  
**Status:** historical source audit and design boundary, updated with the completed implementation outcome below.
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
- NVIDIA [CUDA environment variables](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html) defines visible-device filtering and order. T5500 GPU1 test targets now default to its UUID, `GPU-027a17b6-6c89-5218-6011-b90f4980362d`, so a reboot cannot silently redirect ordinal 0. Historical reports may still show numeric selection from the earlier route.

## Limits and next validation

The recommended separate-module boundary has been implemented as `make gpu-volta`: it builds a filtered PTX 6.0 / `sm_70` module and host target, leaves the CC8 route separate, disables Tensor Core/MMA3 launch paths, and uses the audited DP4A ternary matvec. The full Qwen3-0.6B Q8_0 model path passed context-256/2048 smoke and same-host CPU/GPU logits comparison on physical V100 GPU1; see the [P2.9 result](../history/2026-12-08-p2-9-volta-model.md). The five-run throughput result remains provisional because GPU host threads shared physical CPU cores with the active CPU pilot. Remaining work is the quiet-host repeated baseline and supported-path regression matrix. This remains experimental Qwen3 support, not a general V100, Qwen4 or Inkling support claim. Continue using GPU1 only under the 150 W limit; GPU0, sustained stress and dual-GPU work stay out of scope.
