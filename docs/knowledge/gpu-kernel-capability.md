# Current PTX kernel capability matrix

**Evidence date:** 2026-12-08
**Scope:** static inventory of the normal CC8/CC9 PTX paths plus the bounded, experimentally validated CC7.0 Qwen3 route. Capability is per build target; a passing Volta slice does not make the normal module CC7-compatible.

## Module-wide requirements

The production PTX module begins with `.version 8.0` and `.target sm_80` in [shared/kernels.ptx](../../shared/kernels.ptx#L21). `shared/kernels_t2.ptx.inc` is concatenated into that module by [shared/gpu.asm](../../shared/gpu.asm#L2447). Therefore **every entry in the normal module has a minimum target of CC 8.0**, even where an individual instruction has a lower intrinsic floor. The PTX is loaded and JIT compiled through `cuModuleLoadData` in [gpu.asm](../../shared/gpu.asm#L262).

PTX ISA 8.0 is paired with CUDA 12.0 / driver R525 in NVIDIA's [PTX ISA release notes](https://docs.nvidia.com/cuda/archive/12.0.0/parallel-thread-execution/index.html#release-notes), and CUDA 12.0 GA lists Linux x86_64 driver 525.60.13 as its minimum in the [CUDA 12.0 release notes](https://docs.nvidia.com/cuda/archive/12.0.0/cuda-toolkit-release-notes/index.html). This is the documented baseline for the PTX 8.0 JIT, not a tested minimum. The host calls the CUDA Driver API directly and does not require `nvcc` or `cudart` for this path.

PTX compatibility is forward compatible: NVIDIA documents that PTX targeting compute_80 may be JIT compiled for later targets including sm_120 in the [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html#ptx-compatibility). The Fedora RTX 5060 Ti (CC 12.0, driver 615.71.09) meets this static contract. Runtime remains unverified because the GPU was busy and the project lock was absent.

The PDL build is a separate contract. `make gpu-pdl` generates a module targeted at `sm_90`, inserts `griddepcontrol`, and calls `cuLaunchKernelEx` with the programmatic stream serialization attribute. NVIDIA specifies `griddepcontrol` as CC 9.0+ in the [PTX ISA reference](https://docs.nvidia.com/cuda/archive/12.0.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-griddepcontrol); CUDA 12.0's [Driver API reference](https://docs.nvidia.com/cuda/archive/12.0.1/cuda-driver-api/group__CUDA__EXEC.html) documents the launch API. The static PDL minimum is therefore CC 9.0 and a CUDA 12.0-era driver (Linux R525.60.13 baseline), with runtime still requiring measurement.

## Kernel entries

`Intrinsic floor` identifies a feature-specific lower bound from NVIDIA's PTX ISA. `Effective floor` is the module-wide `.target`, which is controlling for the current normal build. Launch sites identify the host `K_*` dispatch in `shared/gpu.asm`; names without a host handle are present in the module but not looked up/launched by the current host path.

| PTX entry | Operation / notable instructions | Intrinsic floor | Host launch path |
|---|---|---:|---|
| `embed` | Q8 embedding row decode; FP16 scale conversion | Generic PTX | `K_EMBED`, dynamic branch in `gpu_enqueue` (`gpu.asm:1609–1610`) |
| `rmsnorm` | FP32 RMS normalization; warp shuffle and CTA barrier | Generic PTX | `K_RMSNORM` (`gpu.asm:1704`, `1932`) |
| `matvec_q8` | Q8 × FP32 matvec; scalar FP32 FMA and warp reduction | Generic PTX | `K_MATVEC` (`gpu.asm:2099`) |
| `qk_rope` | Q/K normalization, RoPE, KV write; warp reduction and barrier | Generic PTX | `K_QKROPE` (`gpu.asm:1139`, `1784`) |
| `attn_part_g` | GQA split-K attention; warp shuffle and CTA barrier | Generic PTX | `K_ATTNG` (`gpu.asm:1230`, `1812`) |
| `attn_combine` | Merge attention partials | Generic PTX | `K_ATTNC` (`gpu.asm:1951`) |
| `silu_mul` | SiLU gate × up activation | Generic PTX | `K_SILU` (`gpu.asm:1991`) |
| `argmax` | Logit argmax; warp reduction and CTA barrier | Generic PTX | `K_ARGMAX` (`gpu.asm:1002`, `1718`) |
| `advance` | Device-side token chaining and ring output | Generic PTX | `K_ADVANCE` (`gpu.asm:1740`) |
| `sample_tp` | Top-p sampling; warp reductions and CTA barrier | Generic PTX | `K_SAMPLE` (`gpu.asm:1009`, `1725`) |
| `q8_to_t2` | Q8-to-ternary repack; global atomic flag update and FP16 scales | Generic PTX | `K_REPACK` (`gpu.asm:2122`) |
| `matvec_t2q` | Ternary × int8 matvec; `dp4a` | `sm_61` (`dp4a`) | `K_MVT2Q` (`gpu.asm:2078`) |
| `embed_t2` | Ternary embedding decode; FP16 scale conversion | Generic PTX | `K_EMBT2` (`gpu.asm:1057`; also dynamic selection at 1610) |
| `rmsnorm_q` | RMS normalization plus activation quantization; shuffle/barrier | Generic PTX | `K_RMSQ` (`gpu.asm:992`, `1099`, `1267`, `1685`) |
| `silu_q` | SiLU and quantized activation output; warp reductions | Generic PTX | `K_SILUQ` (`gpu.asm:1334`, `1905`) |
| `attn_combine_q` | Combine attention partials into quantized activations | Generic PTX | `K_ATTNCQ` (`gpu.asm:1243`, `1856`) |
| `attn_part_g16` | GQA split-K attention with FP16 KV cache | Generic PTX | `K_ATTNG16` (`gpu.asm:1233`, `1816`) |
| `matmul_t2q_mma` | Batched ternary prefill with int8 `mma.sync` tensor-core ops | `sm_75` for the s8 MMA form | `K_MMT2Q` (`gpu.asm:1392`) |
| `attn_prefill` | Batched prefill attention | Generic PTX | `K_ATTNPF` (`gpu.asm:1187`, `NO_TC_ATTN`) |
| `quant_q` | FP32 activation quantization to Q8 blocks | Generic PTX | `K_QUANTQ` (`gpu.asm:1202`) |
| `kv_quant8` | Quantize KV-cache rows to int8 | Generic PTX | `K_KVQ8` (`gpu.asm:2032`, KV8 build) |
| `attn_dec8` | Decode attention over int8 KV cache; `dp4a` | `sm_61` (`dp4a`) | `K_ADEC8` (`gpu.asm:1214`, `1794`) |
| `attn_prefill8` | Batched prefill attention with int8 KV cache | Generic PTX | `K_APF8` (`gpu.asm:1182`, `NO_TC_ATTN`) |
| `matmul_t2q_mma3` | Ternary prefill with `mma.sync` and `ldmatrix` | `sm_75` for `ldmatrix`/s8 MMA forms | `K_MMA3` (`gpu.asm:1397`, selected by `g_mma3`) |
| `attn_prefill_tcq` | Quantized batched attention using FP16 `mma.sync` / `ldmatrix` | `sm_80` for FP16 `m16n8k16` MMA | `K_ATTNTCQ` (`gpu.asm:1190`) |
| `attn_prefill_tcq8` | Quantized batched attention with int8 KV, FP16 `mma.sync` / `ldmatrix` | `sm_80` for FP16 `m16n8k16` MMA | `K_ATTNTCQ8` (`gpu.asm:1184`) |
| `matmul_t2q_glu` | Fused gate/up projection, SiLU and quantization; `mma.sync` / `ldmatrix` | `sm_75` instruction floor; module floor controls | `K_GLU` (`gpu.asm:1293`) |
| `matmul_t2q` | DP4A batched-prefill reference implementation | `sm_61` (`dp4a`) | No host handle in `fn_names`; generated in `kernels_t2.ptx.inc:4418` |
| `attn_prefill_tc` | Tensor-core prefill attention variant, FP16 `mma.sync` / `ldmatrix` | `sm_80` for FP16 `m16n8k16` MMA | No host handle in `fn_names`; generated in `kernels_t2.ptx.inc:15359` |
| `attn_prefill_tc8` | Tensor-core prefill attention with int8 KV, FP16 `mma.sync` / `ldmatrix` | `sm_80` for FP16 `m16n8k16` MMA | No host handle in `fn_names`; generated in `kernels_t2.ptx.inc:17224` |

The intrinsic minima are documented by NVIDIA: `dp4a` requires CC 6.1+, integer MMA forms used here and `ldmatrix` require CC 7.5+, while `griddepcontrol` requires CC 9.0+. See the [PTX `dp4a` entry](https://docs.nvidia.com/cuda/parallel-thread-execution/#integer-arithmetic-instructions-dp4a), [MMA target notes](https://docs.nvidia.com/cuda/parallel-thread-execution/#multiply-and-accumulate-instruction-mma), [ldmatrix target notes](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-load-instruction-ldmatrix) and [griddepcontrol target notes](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-griddepcontrol).

## Target disposition

| Target | Observed hardware | Existing normal PTX path | Result |
|---|---|---|---|
| Fedora | RTX 5060 Ti, CC 12.0, driver 615.71.09 | PTX `sm_80`, PTX ISA 8.0 | Static compatibility; runtime remains blocked by occupancy and missing GPU lock |
| T5500 normal build | V100-SXM2, CC 7.0, driver 580.196.07 | PTX `sm_80`, PTX ISA 8.0 | Incompatible; the normal `gpu` target still fails closed below CC8.0 |
| T5500 Volta build | V100-SXM2, CC 7.0, driver 580.196.07 | Separate PTX `sm_70`, PTX ISA 6.0, 23 CC7-safe entries | Bounded Qwen3-0.6B Q8_0 model execution and CPU/GPU logits parity passed on GPU1. Route is pinned by UUID to PCI `0000:04:00.0`. KV8/KV16 have only a fixed-prompt context-256 experiment; KV8 shows material logit drift and neither variant improved throughput. Experimental support only; Qwen4/Inkling, ternary full-model, quiet-host throughput, broad KV quality, stress and multi-GPU paths are not validated |

The GPU host selects ordinal 0 from the CUDA-visible device list; `CUDA_VISIBLE_DEVICES` controls which devices are visible and their enumeration order. Every production GPU build requires exactly one visible device before selecting an ordinal or creating a context. The normal backend rejects devices below CC8.0. The separate Volta build accepts CC7.x, then loads only the generated `sm_70` subset. On T5500, filtering to UUID `GPU-027a17b6-6c89-5218-6011-b90f4980362d` selected visible ordinal 0 at physical PCI `0000:04:00.0`; the UUID is preferred over a reboot-sensitive numeric index. The current-branch P2.13i refresh measured Qwen3-0.6B Q8_0 at 555.91 prompt / 484.95 decode tok/s median over three bounded GPU1 runs, with SAFE_CPU token/logit parity; this is not Qwen4/Inkling support or a quiet-host matrix. NVIDIA documents visibility ordering in the [CUDA environment-variable reference](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html) and the capability query in the [Driver API](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__DEVICE.html). See the [current-source refresh](../history/2026-12-09-p2-13i-t5500-current-source-refresh.md), [generic route validation](../history/2026-12-08-p2-13g-generic-gpu-route.md), and [UUID route validation](../history/2026-12-08-p2-13a-gpu-uuid-route.md).

## Bounded CC7.0 operator evidence

On T5500 physical GPU1, the combined Volta module JIT-loaded and resolved all host exports. Separate PTX 6.0 / `sm_70` operator tests passed deterministic parity for Q8_0 × FP32 `matvec_q8`, ternary `matvec_t2q`, and batched ternary `matmul_t2q`. The Qwen3-0.6B Q8_0 end-to-end route completed prefill/decode at context 256 and 2048. Same-machine CPU/GPU logits matched with cosine 1.0, max error `3.01e-05`, and identical top-1. Five UUID-pinned repeat requests generated the same eight token IDs. Their timing is not a quiet-host baseline because the ongoing CPU pilot used the physical cores' SMT siblings. See the [P2.8 operator report](../history/2026-12-08-p2-8-volta-matvec.md), [P2.9 model report](../history/2026-12-08-p2-9-volta-model.md), [UUID route validation](../history/2026-12-08-p2-13a-gpu-uuid-route.md), and [five-run evidence](../history/2026-12-08-p2-13b-volta-repeat.md).

## Reproduction and scope

The normal module's 30 entry names and 27 host slots were enumerated from `shared/kernels.ptx`, `shared/kernels_t2.ptx.inc`, and `shared/gpu.asm`. The Volta module's audited 23 entries are built by `scripts/build_volta_ptx.py`; the `test_build_volta_ptx.py` unit checks exclude Tensor Core/PDL/Ampere-only instructions, while `scripts/test_volta_module.py` JIT-loads the module and resolves the host-facing names. P2.9 supplies the initial bounded model-run evidence; P2.13i refreshes current-branch CPU/Volta parity and a three-run GPU1 baseline (555.91 prompt / 484.95 decode tok/s median) under the 150 W setting. P2.13j adds limited context-256 KV8/KV16 behavior and quality evidence; neither variant is a supported production recommendation. This remains Qwen3-only and distinct from the unvalidated RTX runtime, Qwen4/Inkling project routes and multi-GPU paths.
