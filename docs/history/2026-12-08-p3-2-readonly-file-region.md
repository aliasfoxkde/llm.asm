# P3.2 — Read-only file-backed region

**Date:** 2026-12-08 UTC
**Status:** complete for the reusable host mapping primitive; model integration remains out of scope.

## Implementation

Added `readonly_file_region`, which opens a non-empty regular file with `O_RDONLY`, maps the whole file using `PROT_READ | MAP_PRIVATE`, closes the descriptor, exposes a `const` byte view and records filesystem device/inode identity. It creates the corresponding immutable `MEMORY_REGION_HOST_FILE` descriptor. Close refuses active references/device mappings, retires the region, unmaps it and resets the handle for reopen. The implementation maps the backing file directly; it does not allocate or copy a second table buffer.

The caller must zero-initialize and serialize the handle, retain one canonical handle per source, and prevent external file mutation/truncation for the mapping lifetime. Identity metadata supports future source-manager deduplication. This work does not parse the 40,960,917,696-byte Qwen4 n-gram GGUF shard, implement its lookup/index semantics, or integrate it with model loading.

## Validation

- `make test-readonly-file-region`: deterministic 8,203-byte content, immutable metadata, filesystem identity across close/reopen, busy close with an active reference, missing/empty input rejection, and first/last-byte checks for a sparse 64 MiB file all passed.
- Baseline x86-64 compile flags and `scripts/audit_isa.py --no-avx`: passed, no VEX/AVX instructions.
- Standalone AddressSanitizer + UndefinedBehaviorSanitizer build/run: passed.
- `make test-memory-region`: passed.
- `make docs-check` and `git diff --check`: passed.

The design follows Linux `mmap(2)` read-only private mapping semantics. Read-only access through this view does not prevent an external writer from changing/truncating the file; the caller contract is required to keep backing stable.

See the [P3.2 design note](../planning/2026-12-08-readonly-file-region.md), [machine-readable manifest](evidence/2026-12-08-p3-2-readonly-file-region/manifest.json), and [validation transcript](evidence/2026-12-08-p3-2-readonly-file-region/validation.txt).
