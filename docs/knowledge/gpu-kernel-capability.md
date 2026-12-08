# Current PTX kernel capability matrix

**Evidence date:** 2026-12-08
**Scope:** static inventory of this branch's existing PTX module and driver launch paths; no GPU execution was used to infer compatibility.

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
| T5500 | V100-SXM2, CC 7.0, driver 580.196.07 | Production PTX `sm_80`, PTX ISA 8.0 | Production module is incompatible. Separate CC7.0 smoke and operator modules pass, but production host routing/model execution remain unavailable |

The GPU host selects ordinal 0 from the CUDA-visible device list; `CUDA_VISIBLE_DEVICES` controls which devices are visible and their enumeration order. The backend queries the selected device's compute-capability major/minor with `cuDeviceGetAttribute` before retaining a context or loading PTX. It fails closed with the reported capability when the device is below CC 8.0. NVIDIA documents visibility ordering in the [CUDA environment-variable reference](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html) and the capability query in the [Driver API](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__DEVICE.html).

## Bounded CC7.0 operator evidence

On T5500 physical GPU1, separate PTX 6.0 / `sm_70` modules extracted from the canonical source passed deterministic parity for Q8_0 × FP32 `matvec_q8`, ternary `matvec_t2q`, and batched ternary `matmul_t2q`. Each case covered 37 rows at K=2048, including five tail rows; the prefill case covered three tokens. Q8 maximum absolute/relative errors were 1.11e-6 / 7.63e-7; ternary maximum absolute error was 0.0001221. This proves these isolated entries JIT and execute on the V100. It does not add them to the production host's function table, validate a full model graph, or provide a throughput baseline. See the [P2.8 report](../history/2026-12-08-p2-8-volta-matvec.md) and [raw evidence](../history/evidence/2026-12-08-p2-8-volta-matvec/validation.txt).

## Reproduction and scope

The 30 entry names were enumerated from `shared/kernels.ptx` and `shared/kernels_t2.ptx.inc`; the 27 host function names were compared with `fn_names`/`N_KERNELS` in `shared/gpu.asm`. Special-instruction presence was scanned per entry; PDL requirements were checked in `scripts/gen_t2_ptx.py`, `scripts/pdl_ptx.py` and the `gpu-pdl` Make target. No CUDA context, module JIT, kernel launch or GPU benchmark was performed for this matrix.
