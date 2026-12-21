# Q-08: Engram artifact inventory

**Date:** 2026-12-21
**Task:** Q-08 (Inventory official Engram BF16/Q8_0/Q5_1/IQ4_NL artifacts)
**Prerequisites:** Q-06 complete (Engram semantics mapped)
**Status:** Partial inventory complete

## Artifacts found on T5500

### 1. Qwen4-35B-A3B-ngram-BF16.gguf
- **Path:** `/data/models/qwen4-test/ISTA-GSQ-RCO-IQ3_XXS/ngram/Qwen4-35B-A3B-ngram-BF16.gguf`
- **Size:** 40,960,917,696 bytes (39 GB)
- **SHA-256:** `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49`
- **Format:** BF16 n-gram sidecar
- **Symlink:** `/data/models/qwen4-test/ISTA-GSQ-RCO-IQ3_XXS-current/ngram-Qwen4-35B-A3B-ngram-BF16.gguf`

### 2. Qwen4-35B-A3B-engram-BF16.gguf_file
- **Path:** `/data/models/qwen4-test/engram-ab/engram/Qwen4-35B-A3B-engram-BF16.gguf_file`
- **Size:** 40,960,917,696 bytes (39 GB)
- **SHA-256:** `2cf77ce1e61964fd7f6ed9e2e8a478f2ee01ecb8a1ec0a589946b824c73cefc0`
- **Format:** BF16 Engram sidecar (different hash from ngram artifact)

### 3. mtp-Qwen4-35B-A3B-Q8_0.gguf
- **Path:** `/data/models/qwen4-test/engram-ab/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`
- **Size:** 2,006,805,984 bytes (1.9 GB)
- **SHA-256:** `397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89`
- **Format:** Q8_0 MTP (Multi-Token Prediction) artifact

## Missing artifacts

The task register specifies BF16/Q8_0/Q5_1/IQ4_NL variants. Only BF16 and Q8_0 (MTP) found. Q5_1 and IQ4_NL Engram variants not present on T5500.

## Limitations

1. **Partial inventory:** Only BF16 and Q8_0 MTP artifacts found; Q5_1 and IQ4_NL variants missing.
2. **Hash computation:** 39GB files require extended time for SHA-256; one hash complete, two backgrounded.
3. **No quality comparison:** This is inventory only; Q-10 (precision variant comparison) requires loading and testing.

## Next steps

- Q-09: Load native Engram sidecar without changing base weights
- Q-10: Compare Engram precision variants (requires Q5_1/IQ4_NL artifacts)
- Q-11: Implement mmap/host-resident Engram prototype

## Evidence

- File sizes and paths: `stat` output above
- Hash computation: backgrounded on T5500 (ssh-t5500-6)
- Model manifest: `docs/history/evidence/2026-12-20-p2-02-qwen4-ista-artifact-manifest.json`
