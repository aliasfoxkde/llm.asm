# Qwen4 PLE table lookup contract

**Date:** 2026-12-08 UTC
**Status:** source formula and selected GGUF metadata verified; CPU row lookup prototype validated. No runtime/model integration.

## Question

Can P3.3 implement the selected Qwen4-35B-A3B n-gram table row lookup without guessing about the upstream index formula, history ordering, tensor layout, or EOS behavior?

## Confirmed source behavior

The reference checkout on T5500 is `ggml-org/llama.cpp` commit `72a780e6a6b5e64aee96379f67765760003d7948`. In `src/models/qwen4exp.cpp`, context index 0 is the current token and following indexes are prior tokens, newest first. For each n-gram size from 2 through the configured maximum, upstream multiplies each token ID by its corresponding unsigned 64-bit multiplier and XORs the products. It then selects one head group for that n-gram size and computes each row as `head_offset + mixed % head_vocab_size`. `ggml_get_rows` gathers those rows from `per_layer_token_embd.weight`.

Missing history is EOS padded. Encountering EOS among prior tokens pads that position and all older positions with EOS; a current EOS token does not discard its own prior-token context. The implementation preserves unsigned 64-bit wraparound.

The upstream loader marks this table for lazy reading; PLE use requires mmap-backed weights. Upstream also offers `llama_prefetch_rows` to issue `MADV_WILLNEED` for requested rows. That upstream prefetch behavior is not implemented here.

## Selected artifact metadata

The validated selected artifact is `/data/models/qwen4-test/ISTA-GSQ-RCO-IQ3_XXS/ngram/Qwen4-35B-A3B-ngram-BF16.gguf`, SHA-256 `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49`. Its GGUF metadata identifies architecture `qwen4exp`, n-gram size 3, 8 heads per n-gram, EOS token 248044, and one BF16 tensor `per_layer_token_embd.weight` with shape `[128,160003584]`. The tensor data starts at byte 192; each row is 256 bytes, the file is 40,960,917,696 bytes, and the tensor payload ends exactly at EOF. Sixteen head ranges cover 160,003,086 valid rows, leaving 498 padding rows.

The exact multipliers, offsets, vocabulary sizes, tensor dimensions and known vectors are pinned in `shared/qwen4_ple.c` and `scripts/test_qwen4_ple_reference.py`. Metadata came from the selected GGUF using the T5500 checkout's `gguf-py` `GGUFReader`; the tensor data was not loaded wholesale.

## Validation

- `make test-qwen4-ple`: independent Python oracle, exact metadata/hash vector, context/EOS rules, synthetic raw-row extraction and bounds checks passed.
- Baseline x86-64 no-AVX audit passed for the C test executable.
- ASan + UBSan test build passed.
- On T5500, a bounded `taskset -c 11 nice -n 10` check opened the 40.96 GB shard through the read-only mapping and read only the indexed 256-byte row (row 4,921,427). C and `gguf-py` independently returned FNV-1a `7903596b099a7026` for the same row.
- No GPU was used and no performance benchmark was run.

## Scope and limits

This is a CPU-side format/indexing primitive, not a GGUF parser or inference feature. Callers must supply validated metadata and maintain the backing file's immutability for the mapping lifetime. No model tensor lookup, layer execution, GPU mapping, pinned staging, cache, quantization conversion or end-to-end Qwen4 support is claimed. The selected shard's complete SHA was established by the earlier artifact validation; this row check did not rehash 40.96 GB.

## Primary references

- [Pinned `qwen4exp.cpp`](https://github.com/ggml-org/llama.cpp/blob/72a780e6a6b5e64aee96379f67765760003d7948/src/models/qwen4exp.cpp) — context construction and exact row formula.
- [Pinned model loader](https://github.com/ggml-org/llama.cpp/blob/72a780e6a6b5e64aee96379f67765760003d7948/src/llama-model-loader.cpp) — lazy tensor/mmap behavior.
- [Pinned model hyperparameters](https://github.com/ggml-org/llama.cpp/blob/72a780e6a6b5e64aee96379f67765760003d7948/src/llama-hparams.h) — Qwen4 PLE metadata fields.
- [Selected artifact validation](../history/evidence/2026-12-07-qwen4-ista-pi-artifact-validation.txt) — model, adapter and n-gram file sizes and SHA-256 values.

## Next validation

Before using this primitive in a model path, add a parser/metadata boundary tied to the pinned GGUF format, verify the same rows against upstream `ggml_get_rows` over more than one prompt context, and establish lifecycle ownership for concurrent table reads. GPU access policy remains separately gated by P3.4 onward and the hardware safety prerequisites.
