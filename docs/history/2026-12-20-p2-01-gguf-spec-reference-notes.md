# P2-01 — GGUF spec and llama.cpp reader/quant traits reference notes

**Date:** 2026-12-20
**Task ID:** P2-01 (atomic task register)
**Repository / branch:** `aliasfoxkde/llm.asm` @ `stable`
**Pinned llama.cpp revision:** `7a7142b20f012d06e9a351e3ab0bc9b6553b9475`
**Scope:** document the GGUF format spec and llama.cpp reader/quant traits at the pinned revision; provide source paths for the existing parser and registry.

## GGUF format spec

The GGUF format is a binary container for model weights and metadata. The spec is documented in the llama.cpp repository at the pinned revision. Key sections:

- **Header:** magic number, version, tensor count, metadata key-value pairs.
- **Metadata:** key-value pairs with type tags (string, integer, float, array, etc.).
- **Tensor directory:** name, shape, type, offset, alignment for each tensor.
- **Tensor data:** raw bytes at the specified offsets.

The existing parser in `scripts/gguf_raw_metadata_inventory.py` implements header/metadata parsing and tensor directory validation. It does not implement tensor data reads (P2-06 dequant reference) or model loading (P2-08 loader).

## llama.cpp reader traits

The llama.cpp reader at the pinned revision defines the following traits for quantization types:

- **Type ID:** integer identifier for the quantization type (e.g., F32=0, Q8_0=8, Q4_K=12).
- **Block elements:** number of elements per quantization block (e.g., F32=1, Q8_0=32, Q4_K=256).
- **Block bytes:** number of bytes per quantization block (e.g., F32=4, Q8_0=34, Q4_K=144).

The existing registry in `scripts/gguf_raw_metadata_inventory.py` `GGML_TYPES` pins 15 types with their block element counts and bytes per block from ggml type traits at the pinned revision. Unknown types fail closed instead of being guessed.

## Source paths

- **GGUF parser:** `scripts/gguf_raw_metadata_inventory.py` (header/metadata parsing, tensor directory validation).
- **Quant type registry:** `scripts/gguf_raw_metadata_inventory.py` `GGML_TYPES` (15 types with block element counts and bytes per block).
- **Parser validation tests:** `scripts/test_gguf_raw_metadata_inventory.py` (10 tests: truncation, overflow, unaligned offsets, overlapping tensors, registry diagnostics, fuzz mutations).
- **P2-03/04/05 validation record:** `docs/history/2026-12-20-p2-03-04-05-parser-validation.md` (parser hardening and validation).

## Next tasks

- **P2-06:** implement trusted CPU dequant reference for the first target type (numeric parity with llama.cpp/reference exporter).
- **P2-07:** add one GPU quant kernel behind feature gate (kernel tests and quality report).
- **P2-08:** add model artifact loader for one supported architecture (text-only reference parity).
