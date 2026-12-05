# P1.71 actual IQ2_XXS tensor parity

- **Date:** 2026-12-04
- **Status:** complete for all type-16 tensors in the pinned artifact; generic-reader integration remains separate.
- **Artifact:** `Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf`, immutable revision `f0da1097633dd7c2f5733e4077cff861be122245`, 10,608,205,952 bytes. Its SHA256 is pinned in the model manifest and was not recomputed during this task.
- **Metadata:** fetched exact bytes `0–11,977,855`, ending immediately before the GGUF data section at offset `11,977,856`; no tensor payload was in the metadata range. The 704-record GGUF v3 tensor table identifies six type-16 IQ2_XXS tensors. The range SHA256 is `7f05c23c2604e70ab30dc7ee9d86e1da0d8820454608043a72a07a4f8d1c008b`. See the [inventory evidence](evidence/2026-12-04-p1-71-iq2-xxs-inventory.json).
- **Validation:** all six exact tensor ranges were streamed sequentially in 16,384-block chunks through the standalone Python decoder and compiled C oracle. Python/C float32 outputs matched bitwise across 1,051,066,368 payload bytes / 15,925,248 blocks. Only hashes and metadata were retained. See the [per-tensor manifest](evidence/2026-12-04-p1-71-iq2-xxs-actual-tensors.json) and [run record](evidence/2026-12-04-p1-71-iq2-xxs-actual-tensors.txt).
- **Regression:** 60 tests passed across existing GGUF reads, quantization decoders, conversion metadata, and IQ3_XXS/IQ2_XXS decoder and verifier coverage. See [captured output](evidence/2026-12-04-p1-71-iq2-xxs-regression.txt).
- **Metadata parser note:** Python `gguf` 0.19.0 rejects an unrelated type ID 42 when it instantiates payload views. The parser's tensor-instantiation method was bypassed to inspect already parsed GGUF header fields. This task's exact header range did not include any tensor bytes.
- **Limits:** no generic reader, converter, `llm.asm` inference, adapter, quality, throughput, or GPU behavior was tested.

## Next atomic task

**P1.72 — integrate type 16 in `GGUF.read_f32` with synthetic shape/alignment/truncation tests; preserve the Qwen3-only converter architecture guard.**
