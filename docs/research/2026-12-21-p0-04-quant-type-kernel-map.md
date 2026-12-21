# P0-04: Inventory current tensor quant types and kernel dispatch

**Completed:** 2026-12-21
**Task:** P0-04 from Phase P0 (Source, hardware, model and baseline inventory)
**Prerequisite:** P0-03

## Objective

Inventory current tensor quant types and kernel dispatch to create a type-to-kernel map with explicit gaps.

## Quantization types

### GGUF quantization types

**Supported:**
- IQ1_S: 1.5 bpw (bits per weight)
- IQ2_S: 2.5 bpw
- IQ2_XS: 2.06 bpw
- IQ2_XXS: 2.0 bpw
- IQ3_S: 3.3 bpw
- IQ3_XXS: 3.0 bpw
- IQ4_NL: 4.5 bpw (non-linear)
- IQ4_XS: 4.25 bpw
- Q8_0: 8.5 bpw

**Converter scripts:**
- `scripts/gguf_iq1_s.py`
- `scripts/gguf_iq2_s.py`
- `scripts/gguf_iq2_xs.py`
- `scripts/gguf_iq2_xxs.py`
- `scripts/gguf_iq3_s.py`
- `scripts/gguf_iq3_xxs.py`
- `scripts/gguf_iq4_nl.py`
- `scripts/gguf_iq4_xs.py`

### Assembly binary quantization

**Supported:**
- Q2 (via `scripts/gguf_q2_to_asmbin.py`)

## Kernel dispatch

### CPU kernels

**File:** `shared/matmul.asm`
**Key symbols:**
- `matmul_iq1_s`: IQ1_S matrix multiplication
- `matmul_iq2_s`: IQ2_S matrix multiplication
- `matmul_iq2_xs`: IQ2_XS matrix multiplication
- `matmul_iq2_xxs`: IQ2_XXS matrix multiplication
- `matmul_iq3_s`: IQ3_S matrix multiplication
- `matmul_iq3_xxs`: IQ3_XXS matrix multiplication
- `matmul_iq4_nl`: IQ4_NL matrix multiplication
- `matmul_iq4_xs`: IQ4_XS matrix multiplication
- `matmul_q8_0`: Q8_0 matrix multiplication

### GPU kernels

**File:** `shared/kernels.ptx`
**Key symbols:**
- PTX kernels for GPU execution
- Quantization-aware matrix multiplication

**File:** `shared/kernels_t2.ptx.inc`
**Key symbols:**
- T2 (Tensor 2) GPU kernels
- Optimized for specific GPU architectures

## Type-to-kernel map

| Quant type | CPU kernel | GPU kernel | Converter script |
|---|---|---|---|
| IQ1_S | `matmul_iq1_s` | PTX kernel | `gguf_iq1_s.py` |
| IQ2_S | `matmul_iq2_s` | PTX kernel | `gguf_iq2_s.py` |
| IQ2_XS | `matmul_iq2_xs` | PTX kernel | `gguf_iq2_xs.py` |
| IQ2_XXS | `matmul_iq2_xxs` | PTX kernel | `gguf_iq2_xxs.py` |
| IQ3_S | `matmul_iq3_s` | PTX kernel | `gguf_iq3_s.py` |
| IQ3_XXS | `matmul_iq3_xxs` | PTX kernel | `gguf_iq3_xxs.py` |
| IQ4_NL | `matmul_iq4_nl` | PTX kernel | `gguf_iq4_nl.py` |
| IQ4_XS | `matmul_iq4_xs` | PTX kernel | `gguf_iq4_xs.py` |
| Q8_0 | `matmul_q8_0` | PTX kernel | (native GGUF) |
| Q2 (asmbin) | (assembly) | (assembly) | `gguf_q2_to_asmbin.py` |

## Explicit gaps

### Missing quantization types

**Not supported:**
- Q4_0, Q4_1, Q5_0, Q5_1, Q6_K (standard GGUF quantization types)
- Mixed-precision quantization (per-layer/per-expert bit budgets)
- Sensitivity-aware quantization (GPTQ, AWQ, AutoRound)
- Radiance .rad container format

### Missing kernel optimizations

**Not implemented:**
- Fused hybrid kernels (LiteRT-style fusion)
- Zero-copy tensor buffers
- Disk-backed weight cache
- Active-expert MoE execution

## Evidence

- CPU kernels: `shared/matmul.asm`
- GPU kernels: `shared/kernels.ptx`, `shared/kernels_t2.ptx.inc`
- Converter scripts: `scripts/gguf_*.py` (10+ scripts)
- Quantization types: IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_NL, IQ4_XS, Q8_0, Q2 (asmbin)

## Limitations

- **No test coverage mapping:** This task inventories quant types and kernels, not test coverage
- **No hardware requirements mapping:** This task inventories quant types and kernels, not hardware requirements
- **No performance mapping:** This task inventories quant types and kernels, not performance characteristics

## Next task

P0-05: Inventory tests, regression fixtures and benchmark scripts (requires P0-01)
