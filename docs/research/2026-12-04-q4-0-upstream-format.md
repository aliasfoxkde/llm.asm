# Q4_0 upstream storage and quantization rules

**Date:** 2026-12-04  
**Status:** Source-verified format contract for P1.7; implementation is not yet present.

## Scope and pinned source

P1.7 pins the reference format to `ggml-org/llama.cpp` commit [`7a7142b20f012d06e9a351e3ab0bc9b6553b9475`](https://github.com/ggml-org/llama.cpp/commit/7a7142b20f012d06e9a351e3ab0bc9b6553b9475). The SHA was read from `git ls-remote https://github.com/ggml-org/llama.cpp.git refs/heads/master` on 2026-12-04. The relevant source files were fetched from `raw.githubusercontent.com` at that immutable SHA and hashed locally; hashes are recorded in [the P1.7 evidence](../history/evidence/2026-12-04-p1-7-q4-0-source-pin.txt).

## Confirmed Q4_0 block contract

- `QK4_0` is 32 logical values. `block_q4_0` is exactly one `ggml_half d` followed by 16 packed bytes `qs`; the compile-time size assertion is `sizeof(ggml_half) + QK4_0 / 2`, or **18 bytes per block**. There is no padding inside a block. The type enum is `GGML_TYPE_Q4_0 = 2` (a tensor type ID, not the model-wide `general.file_type`). See [`ggml-common.h`](https://github.com/ggml-org/llama.cpp/blob/7a7142b20f012d06e9a351e3ab0bc9b6553b9475/ggml/src/ggml-common.h#L194-L199) and [`ggml.h`](https://github.com/ggml-org/llama.cpp/blob/7a7142b20f012d06e9a351e3ab0bc9b6553b9475/ggml/include/ggml.h#L218-L227).
- For a 2-D tensor row whose first/contiguous dimension is `K`, `K` must be divisible by 32. `ggml_row_size(Q4_0, K) = 18 * K / 32`. The reference dequantizer asserts the same block divisibility. The row has no internal padding; GGUF tensor-level alignment is separate. See [`ggml.c`](https://github.com/ggml-org/llama.cpp/blob/7a7142b20f012d06e9a351e3ab0bc9b6553b9475/ggml/src/ggml.c#L1360-L1365), [`ggml-quants.c`](https://github.com/ggml-org/llama.cpp/blob/7a7142b20f012d06e9a351e3ab0bc9b6553b9475/ggml/src/ggml-quants.c#L110-L140), and the dequantizer at [lines 462–480](https://github.com/ggml-org/llama.cpp/blob/7a7142b20f012d06e9a351e3ab0bc9b6553b9475/ggml/src/ggml-quants.c#L462-L480).
- `quantize_row_q4_0_ref` is explicitly described as the deterministic model-file creation reference. For each 32-value block it scans in increasing index order, updating the signed extremum only when `abs(v)` is strictly greater than the current absolute maximum. Therefore equal-magnitude ties keep the first extremum.
- The signed scale is `d = max_value / -8`; `id = 1/d` when nonzero, otherwise 0. For `j=0..15`, it computes `q0 = min(15, (int8_t)(x[j] * id + 8.5f))` and `q1 = min(15, (int8_t)(x[j+16] * id + 8.5f)`. The C float-to-int cast truncates toward zero. `q0` occupies the low nibble and `q1` the high nibble of `qs[j]`.
- Dequantization reads low/high nibbles, subtracts 8, and multiplies by the stored half scale: `y[j]=((qs[j]&15)-8)*d`; `y[j+16]=((qs[j]>>4)-8)*d`.
- An all-zero block has scale 0, inverse 0, and packed nibble value 8 for every element (`0x88` in each packed byte); dequantized values remain zero. This follows directly from the pinned reference implementation and should be an explicit known-vector case in P1.8.
- The reference code does not define a useful NaN policy. A new exporter should reject non-finite input values rather than rely on float-to-integer behavior for NaN/Inf.

The implementation is in [`quantize_row_q4_0_ref`](https://github.com/ggml-org/llama.cpp/blob/7a7142b20f012d06e9a351e3ab0bc9b6553b9475/ggml/src/ggml-quants.c#L110-L140); `dequantize_row_q4_0` is at [lines 462–480](https://github.com/ggml-org/llama.cpp/blob/7a7142b20f012d06e9a351e3ab0bc9b6553b9475/ggml/src/ggml-quants.c#L462-L480). The generic CPU `quantize_row_q4_0` wrapper calls the reference routine in [`ggml-cpu/quants.c`](https://github.com/ggml-org/llama.cpp/blob/7a7142b20f012d06e9a351e3ab0bc9b6553b9475/ggml/src/ggml-cpu/quants.c#L23-L28).

## GGUF and this repository's container boundary

GGUF assigns each tensor a name, dimensions, `ggml_type`, and byte offset. `general.alignment` controls tensor data alignment; the default is 32 bytes. The tensor data section is aligned, and each tensor's byte length is padded to that alignment before the following tensor offset. Those are GGUF container rules, not extra bytes inside Q4_0 blocks or rows. See [`gguf.h`](https://github.com/ggml-org/llama.cpp/blob/7a7142b20f012d06e9a351e3ab0bc9b6553b9475/ggml/include/gguf.h#L20-L47) and [`gguf.cpp`](https://github.com/ggml-org/llama.cpp/blob/7a7142b20f012d06e9a351e3ab0bc9b6553b9475/ggml/src/gguf.cpp#L790-L815).

This repository does **not** currently store Q4_0 GGUF blocks. Its exporter writes custom `.asmbin` Q8 rows as `[K int8 values][K/32 scales]`, and the loader computes row strides from the Q8 scale mode. The GGML Q8_0 layout (`half scale` followed by 32 int8 values) is also different from this project's split Q8 layout. Therefore, Q4_0 bytes cannot be substituted into the current Q8 tensor region. P1.9 must add versioned per-tensor storage metadata and validated row/block byte sizing while preserving existing `.asmbin` readers. See [the local exporter](../../scripts/export_weights.py) and [the local loader](../../shared/transformer.asm).

## Implementation contract for P1.8/P1.9

1. Use the pinned reference math above as the independent quantizer oracle; do not copy an architecture-specific fast quantizer as the golden implementation.
2. Emit one 18-byte block for each consecutive 32 input values, using little-endian IEEE binary16 for `d` and packed low/high nibbles in the specified half-block order.
3. Require finite inputs and a row width divisible by 32. Reject unsupported shapes instead of silently padding or truncating.
4. Verify exact known vectors, ties, positive/negative extrema, zero blocks, saturation behavior, and dequantized values against an independent implementation.
5. Keep tensor-level container padding separate from block payload size. In `.asmbin`, persist type, dimensions, payload offset/length and format version explicitly; do not inherit GGUF alignment semantics without deliberately implementing them.
6. Preserve existing Q8 v1/v2 files and the default exporter until old-file and malformed-metadata regressions pass.

## Evidence class and next validation

The layout, enum value, quantization reference, dequantizer, row sizing and GGUF alignment rules are source-verified at the pinned commit. No Q4_0 implementation or quality claim is implied. P1.8 must add deterministic vectors and error reports before any SIMD kernel work.
