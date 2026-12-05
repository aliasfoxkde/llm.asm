# P1.75 actual IQ2_XS tensor parity

- **Date:** 2026-12-04
- **Status:** complete for all type-17 tensors in the pinned artifact; generic-reader integration remains separate.
- **Artifact:** `Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf`, immutable revision `f0da1097633dd7c2f5733e4077cff861be122245`, size 10,608,205,952 bytes. Its whole-file SHA256 is pinned in the manifest and was not recomputed here.
- **Metadata:** exact HTTP range bytes `0–11,977,855` ended at GGUF data offset `11,977,856`; it included no tensor payload. The 704-entry GGUF table identifies six type-17 tensors. Header-range SHA256: `7f05c23c2604e70ab30dc7ee9d86e1da0d8820454608043a72a07a4f8d1c008b`. See the [inventory](evidence/2026-12-04-p1-75-iq2-xs-inventory.json).
- **Validation:** all six actual tensors were streamed sequentially in 16,384-block chunks through the standalone Python decoder and compiled C oracle. Outputs matched bitwise across 1,178,468,352 payload bytes / 15,925,248 blocks. Payloads were not persisted. See the [hash manifest](evidence/2026-12-04-p1-75-iq2-xs-actual-tensors.json) and [range record](evidence/2026-12-04-p1-75-iq2-xs-actual-tensors.txt).
- **Regression:** 71 tests passed across existing GGUF readers, quant decoder/oracle suites, conversion metadata and IQ2_XS actual-inventory checks. See [captured output](evidence/2026-12-04-p1-75-iq2-xs-regression.txt).
- **Parser note:** Python `gguf` 0.19.0 cannot instantiate unrelated GGML type ID 42; the tensor-instantiation method was bypassed while reading parsed header records. The exact range ended before payload data.
- **Limits:** no generic reader, conversion, inference, adapter, semantic quality, throughput, or GPU behavior was tested.

## Next atomic task

**P1.76 — integrate type 17 in `GGUF.read_f32` with synthetic shape/alignment/truncation tests; preserve the Qwen3-only converter architecture gate.**
