# P1.9 — Tensor metadata codec progress

- **Date:** 2026-12-04
- **Task ID:** P1.9 (in progress; not accepted)
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `402f2ab`
- **End commit:** see containing progress commit
- **Agent/runtime:** Codex; exact model/runtime version unknown
- **Skills used:** repository `task-execution`, `docs-maintenance`; benchmarking guidance referenced for deterministic evidence expectations.
- **Tools:** `rg`, `sed`, `apply_patch`, Python 3, Git
- **Scope:** define and validate a standalone versioned tensor descriptor table; exporter/container and assembly loader integration remain outstanding
- **Evidence class:** test-verified codec behavior

## Progress

Added `scripts/asmbin_metadata.py` with a versioned, fixed-width descriptor table. Descriptors encode tensor identity and layer, storage dtype/layout, rank and dimensions, absolute byte offset, and byte length. It recognizes F32, split-row Q8 with FP16/FP32 scales, and GGML Q4_0 blocks. Shape/layout length checks reject incompatible rows. Decoder checks header/version/entry sizes, exact table length, identities, duplicate descriptors, in-file ranges, and overlapping tensor ranges.

Added `scripts/test_asmbin_metadata.py` with five tests for descriptor round-trip and malformed header, table size, storage length, file range, duplicate identity, and overlap rejection.

## Validation

- `python3 scripts/test_asmbin_metadata.py` — 5 tests passed; output is in [codec test evidence](evidence/2026-12-04-p1-9-metadata-codec-tests.txt).
- `python3 -m py_compile scripts/asmbin_metadata.py scripts/test_asmbin_metadata.py` — passed.
- `git diff --check` — passed.

## Limitations and next subtask

P1.9 is not complete. The exporter does not yet append or advertise this table, and `shared/transformer.asm` does not parse it. No old-file compatibility, new-container round-trip, loader malformed-descriptor, or inference test was run in this substep. Next: integrate descriptor emission into a versioned exporter output while preserving v1/v2 output, then extend loader validation and regress both formats. Q4_0 remains metadata-only and is not inferable yet.
