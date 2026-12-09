# P1.7 — Pinned Q4_0 format research

- **Date:** 2026-12-04
- **Task ID:** P1.7
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `954d0c6`
- **End commit:** see containing task record in Git history
- **Agent/runtime:** Codex; exact model/runtime version unknown
- **Skills used:** global `mattpocock-skills:research` (direct source investigation and a single repo research note), repository `task-execution`, and `docs-maintenance`. The research skill recommends a background researcher; this session's policy disallows subagent creation, so the primary-source work was done directly.
- **Tools:** `web__run` against pinned GitHub source pages, `git ls-remote`, `curl` for immutable raw source, `sha256sum`, `rg`, `sed`, `apply_patch`, documentation-link validation
- **Scope:** pin upstream Q4_0 layout, scale and packing math, row sizing, container alignment, and compatibility requirements for local exporter/loader
- **Evidence class:** source-verified

## Findings

Pinned `ggml-org/llama.cpp` to `7a7142b20f012d06e9a351e3ab0bc9b6553b9475`. The pinned reference defines Q4_0 as 32 values per block, a binary16 scale plus 16 packed bytes, exactly 18 bytes, type ID 2, and a reference quantizer/dequantizer with signed-extremum scale and low/high nibbles for the first/second 16-value halves. `K` must be divisible by 32; rows are `18*K/32` bytes without internal padding. GGUF aligns the tensor data area and tensor payload offsets separately (default alignment 32), which must not be confused with Q4_0 block layout.

The repository's current `.asmbin` exporter uses a custom split Q8 row (`K` int8 weights followed by scales), and its loader calculates strides for that layout. Directly replacing those bytes with GGML Q4_0 blocks would be incompatible; P1.9 must provide versioned per-tensor metadata and validation.

Full format rules, known-vector implications and sources are in [the P1.7 research note](../research/2026-12-04-q4-0-upstream-format.md). Immutable source file checksums are in [the source pin evidence](evidence/2026-12-04-p1-7-q4-0-source-pin.txt).

## Validation

- `git ls-remote` returned the pinned upstream master SHA recorded above.
- Seven relevant source files were fetched from that immutable revision and hashed. The checksums are retained in the evidence file.
- Local exporter/loader source was read to verify the existing Q8 layout and identify the container compatibility boundary.
- No implementation tests apply to this research-only task. P1.8 owns the quantizer and deterministic known-vector tests.

## Next task

P1.5 remains blocked until a safe SSE4.2/scalar-compatible Q8 path is implemented and verified. P1.6 fallback-selection coverage remains open. P1.8 can proceed from this format reference once the current safe-backend prerequisite work is resolved or explicitly sequenced.
