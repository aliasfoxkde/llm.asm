# P3.2 — Read-only canonical file backing

**Status:** generic Linux file mapping primitive and deterministic host tests complete; not integrated with a model loader or GPU mapping.

## Contract

`readonly_file_region` opens a non-empty regular file read-only, maps the complete file with `PROT_READ | MAP_PRIVATE`, and closes the file descriptor after mapping. It exposes a `const uint8_t *`, byte length, filesystem device/inode identity, and a `MEMORY_REGION_HOST_FILE` / `MEMORY_REGION_IMMUTABLE` lifecycle descriptor. The mapping remains file-backed and demand-paged; the module does not allocate a second buffer or copy the file into heap memory.

The caller zero-initializes the descriptor, keeps its address stable while open (the region points to its embedded device-mapping slots), serializes all operations, and ensures the backing file is not modified or truncated while mapped. A close request returns busy while CPU references or device mappings are active. Successful close transitions through retirement, calls `munmap`, and clears the descriptor so it can be reopened. If `munmap` fails, the descriptor remains retiring so the caller can retry cleanup.

Filesystem device and inode values let a future source manager recognize multiple paths to the same backing file. This module does not include a process-wide registry; callers should retain one canonical handle per source. Multiple mappings of the same file still refer to the same file-backed page cache and do not create independent table copies.

## Validation

`make test-readonly-file-region` checks an 8,203-byte deterministic byte pattern, immutable region metadata, filesystem identity across close/reopen, busy close with an in-flight reference, missing and empty source rejection, and mapping/reading the boundaries of a sparse 64 MiB file. The target uses baseline x86-64 flags and runs the no-AVX instruction audit. The same test passes under AddressSanitizer and UndefinedBehaviorSanitizer.

## Boundaries

- This primitive does not parse GGUF or define n-gram/Engram/PLE indexing, row shape, or lookup semantics.
- The inventoried Qwen4 n-gram shard is a 40,960,917,696-byte BF16 GGUF artifact with a pinned hash. P3.3 maps the artifact for a bounded CPU row lookup using caller-supplied metadata; this P3.2 primitive itself still does not parse GGUF.
- No pinning, CUDA host registration, device mapping, transfer, cache, or inference integration is implemented.
- File immutability is a caller contract. Read-only mapping prevents writes through this view, not external writers; external truncation may invalidate access.

## References

- Linux man-pages [`mmap(2)`](https://man7.org/linux/man-pages/man2/mmap.2.html) documents `PROT_READ`, `MAP_PRIVATE`, mapping lengths and unmapping.
- Linux man-pages [`open(2)`](https://man7.org/linux/man-pages/man2/open.2.html) and [`fstat(2)`](https://man7.org/linux/man-pages/man2/stat.2.html) describe read-only descriptor opening and file identity/size metadata.
- [P3.1 region lifecycle contract](2026-12-08-memory-region-contract.md) provides the ownership, reference and retirement semantics.
- [P3.3 Qwen4 PLE lookup contract](../research/2026-12-08-qwen4-ple-lookup-contract.md) records the exact upstream row formula, selected metadata and bounded real-row parity check.
- [Qwen4 target inventory](../research/2026-12-05-qwen4-model-target.md) and [validated selected Qwen4 artifacts](../history/evidence/2026-12-07-qwen4-ista-pi-artifact-validation.txt) identify the unintegrated n-gram shard.
