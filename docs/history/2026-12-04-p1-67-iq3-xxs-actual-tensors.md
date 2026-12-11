# P1.67 actual IQ3_XXS tensor parity

- **Date:** 2026-12-04
- **Status:** complete for the two actual IQ3_XXS tensors in this pinned artifact; generic reader integration and model/runtime support are separate work.
- **Artifact:** `Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf`, immutable repository revision `f0da1097633dd7c2f5733e4077cff861be122245`, 10,608,205,952 bytes. Its SHA256 is pinned in the model manifest and was not recomputed in this ranged validation.
- **Tensor inventory:** GGUF v3 table contains 704 tensors and two GGML type-18 IQ3_XXS tensors: `blk.12.ffn_gate_up_exps.weight` and `blk.16.ffn_gate_up_exps.weight`. Each has shape `[2304, 2304, 128]` and 260,112,384 payload bytes. The exact offsets and observed type counts are in the [inventory manifest](evidence/2026-12-04-p1-67-iq3-xxs-inventory.json). The other 702 tensors use other GGML types.
- **Metadata extraction note:** Python `gguf` 0.19.0 rejected another GGML type ID (42) when instantiating tensor payload views. To inspect the GGUF table, its tensor-instantiation method was bypassed while retaining the parsed record fields. Fetching the first 32 MiB ensured the full metadata table was available; the GGUF data section begins at byte 11,977,856, so this range included about 20 MiB of the first tensor payload in a temporary sparse file. The file was deleted; no model payload was stored in the repository. The pinned whole-artifact hash remains not recomputed.
- **Validation:** both actual type-18 tensors (520,224,768 bytes total / 5,308,416 blocks) were streamed sequentially from exact HTTP 206 byte ranges in 16,384-block chunks. Python decoder and compiled C oracle outputs matched bitwise for every chunk. Only payload/output hashes and metadata were retained. See the [actual hash manifest](evidence/2026-12-04-p1-67-iq3-xxs-actual-tensors.json) and [range run record](evidence/2026-12-04-p1-67-iq3-xxs-actual-tensors.txt).
- **Regression:** 49 tests passed across the existing GGUF readers, quantization decoders, conversion metadata and P1.66/P1.67 IQ3_XXS checks. See [captured output](evidence/2026-12-04-p1-67-iq3-xxs-regression.txt).
- **Limits:** no generic-reader actual tensor parity, conversion, `llm.asm` inference, adapter behavior, quality, throughput, or GPU execution was tested.

## Next atomic task

**P1.68 — integrate type 18 in `GGUF.read_f32` with synthetic shape/alignment/truncation tests; preserve the Qwen3-only converter architecture gate.**
