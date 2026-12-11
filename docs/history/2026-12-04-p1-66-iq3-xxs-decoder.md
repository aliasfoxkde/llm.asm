# P1.66 standalone IQ3_XXS decoder

- **Date:** 2026-12-04
- **Status:** complete for standalone synthetic decoding; actual tensors and GGUF reader/converter/runtime remain unvalidated.
- **Upstream:** [`ggml-org/llama.cpp` commit `171527522610996f5f0acf12334e185156ca8f44`](https://github.com/ggml-org/llama.cpp/tree/171527522610996f5f0acf12334e185156ca8f44). The source `ggml-quants.c` SHA256 is `1665bffa9c0ef0e692f8799523a729879960a6aa07adaa32f9efb41f7076a3da`; `ggml-common.h` SHA256 is `0061131b615c5721fc88a78feeb22c1f8c450f1c2646a317d80796a653bf595c`.
- **Format:** GGML type 18, 256 values per 98-byte block: FP16 `d`, 64 grid-index bytes, and 32 packed scale/sign bytes. It uses a 256-entry `iq3xxs_grid` and 128-entry `ksigns_iq2xs`; packed little-endian table hashes are recorded in the [machine evidence](evidence/2026-12-04-p1-66-iq3-xxs-decoder.json).
- **Implementation:** independent NumPy decoder in [`gguf_iq3_xxs.py`](../../scripts/gguf_iq3_xxs.py) and a small compiled C oracle in [`iq3_xxs_upstream_oracle.c`](../../scripts/reference/iq3_xxs_upstream_oracle.c), implementing the pinned upstream dequantization loop and tables.
- **Validation:** five tests passed, including pinned table hashes, directed grid/sign/scale checks, seeded multi-block cases with zero/negative/special FP16 scales, and malformed shape/payload lengths. Python and C outputs compare bitwise as float32. See [captured test output](evidence/2026-12-04-p1-66-iq3-xxs-tests.txt).
- **Limits:** no real tensor payload, generic GGUF reader, converter, model inference, quality, throughput, adapter, or GPU path was exercised.

## Next atomic task

**P1.67 — establish the tensor inventory from the pinned IQ3_XXS artifact's GGUF metadata, then stream each actual type-18 tensor through the standalone decoder and compiled oracle; compare outputs bitwise and retain hashes/metadata only.**
