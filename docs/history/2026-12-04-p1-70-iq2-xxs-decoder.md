# P1.70 standalone IQ2_XXS decoder

- **Date:** 2026-12-04
- **Status:** complete for standalone synthetic decoding; actual tensors and generic-reader/converter/runtime paths remain unvalidated.
- **Upstream:** official [`ggml-org/llama.cpp` commit `171527522610996f5f0acf12334e185156ca8f44`](https://github.com/ggml-org/llama.cpp/tree/171527522610996f5f0acf12334e185156ca8f44). Exact `ggml-quants.c` and `ggml-common.h` file hashes are in the [machine evidence](evidence/2026-12-04-p1-70-iq2-xxs-decoder.json).
- **Format:** GGML type 16; 256 values in a 66-byte block (FP16 `d` plus 32 uint16 words); 256-entry `iq2xxs_grid` and 128-entry `ksigns_iq2xs`, both with pinned packed hashes.
- **Implementation:** independent Python decoder in [`gguf_iq2_xxs.py`](../../scripts/gguf_iq2_xxs.py) and compiled C oracle in [`iq2_xxs_upstream_oracle.c`](../../scripts/reference/iq2_xxs_upstream_oracle.c), following the pinned upstream type layout and dequantization formula.
- **Validation:** five deterministic tests passed: codebook/sign table hashes, directed grid/sign/scale case, seeded nine-block fixtures with zero/negative/special FP16 scales, zero/negative scale behavior, and malformed shape/payload sizes. Python and C float32 outputs match bitwise. See [test output](evidence/2026-12-04-p1-70-iq2-xxs-tests.txt).
- **Limits:** no actual tensor, GGUF reader, converter, model inference, quality, throughput, adapter, or GPU behavior was tested.

## Next atomic task

**P1.71 — fetch only the GGUF header/tensor table range for the pinned IQ3_XXS artifact, establish the exact type-16 tensor set and offsets, then stream every such tensor through the standalone Python/C decoders; retain hashes/metadata only.**
