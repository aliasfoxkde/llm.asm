# P2-06 — Trusted CPU dequant reference for Q8_0 (2026-12-20)

**Date:** 2026-12-20
**Task ID:** P2-06 (atomic task register)
**Repository / branch:** `aliasfoxkde/llm.asm` @ `stable`
**Start commit:** `0cd1b0a6` · **End commit:** (this record)
**Agent/runtime:** omp (T5500 proxy/Turbo)
**Skills:** none recorded
**Tools:** `python3 -m pytest scripts/test_ggml_q8_0.py scripts/test_q8_0_upstream_oracle.py`
**Scope:** implement a trusted CPU dequant reference for the first target type (Q8_0) and prove numeric parity against an independent compiled oracle transcribed from the pinned llama.cpp source.
**Files/artifacts:** [scripts/ggml_q8_0.py](../../scripts/ggml_q8_0.py), [scripts/reference/q8_0_upstream_oracle.c](../../scripts/reference/q8_0_upstream_oracle.c), [scripts/test_ggml_q8_0.py](../../scripts/test_ggml_q8_0.py), [scripts/test_q8_0_upstream_oracle.py](../../scripts/test_q8_0_upstream_oracle.py)
**Tests:** `python3 -m pytest scripts/test_ggml_q8_0.py scripts/test_q8_0_upstream_oracle.py -q` → exit 0, 17 passed (0.68s)
**Measurements:** not applicable (no hardware measurement)
**Decisions:** none new; builds on D-014 (direct mmap GGUF) and the P2-05 registry.
**Evidence class:** test-verified
**Limitations/blockers:** Q8_0 only; no other quant types dequantized yet (P2-07 GPU kernel, P2-08 loader). Oracle is a minimal transcription of the pinned formula, not an executed upstream binary.
**Next task:** P2-07 (add one GPU quant kernel behind feature gate).

## Implementation

`scripts/ggml_q8_0.py` provides two functions:

- `quantize_q8_0(values)`: packs float32 values into 34-byte Q8_0 blocks (fp16 scale + 32 signed int8). Validates positive multiple of 32, finite values. Scale = amax/127, rounding via floor/ceil with clip to [-127, 127].
- `dequantize_q8_0(blocks, elements)`: decodes 34-byte blocks back to float32. Validates element count is a positive multiple of 32 and payload length matches exactly.

The GGUF reader path (`scripts/gguf_q2_to_asmbin.py` `read_f32` Q8_0 branch) uses the same 34-byte block layout: fp16 scale followed by 32 signed int8 values, decoded as `q * d` in source order.

## Oracle parity

`scripts/reference/q8_0_upstream_oracle.c` is a minimal compiled transcription of the pinned `block_q8_0` / `dequantize_row_q8_0` from llama.cpp commit `171527522610996f5f0acf12334e185156ca8f44`. It reads 34-byte blocks, converts the fp16 scale to float32, and computes `q * d` for each of the 32 values.

`scripts/test_q8_0_upstream_oracle.py` compiles the oracle with `gcc -O2 -std=gnu11 -shared -fPIC`, loads it via ctypes, and compares the Python GGUF reader's `read_f32` output against the oracle for three synthetic blocks with known scale hex values (`003c`, `0038`, `0040`) and deterministic int8 codes. The test asserts exact array equality (`np.testing.assert_array_equal`), establishing bit-exact numeric parity.

## Test coverage

| Test file | Tests | Covers |
|---|---|---|
| `test_ggml_q8_0.py` | 16 | Empty input, invalid length, non-finite values, single block, multiple blocks, all-zeros, scale correctness, round-trip quantize→dequantize, edge cases |
| `test_q8_0_upstream_oracle.py` | 1 | Python decoder matches compiled pinned formula (bit-exact) |

## Limitations

- Q8_0 only; IQ4_NL, Q4_K, Q5_K, IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ1_S, IQ2_S, IQ4_XS, Q6_K, Q2_0 are not yet covered by a trusted dequant reference.
- The oracle is a transcription of the pinned formula, not an executed upstream binary. It establishes parity with the documented formula, not with a running llama.cpp process.
- No GPU kernel (P2-07) or model loader (P2-08) exists yet.
