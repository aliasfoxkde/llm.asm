# P3.1 — Memory-region ownership and lifecycle contract

**Status:** contract prototype and deterministic host tests complete; no memory backend or runtime integration.  
**Scope:** define the stable ownership/lifetime boundary before file-backed tables, pinned staging, or per-GPU residency are implemented.

## Region descriptor

A region is a byte range with one canonical backing and explicit metadata:

| Field | Contract |
|---|---|
| Backing | Host anonymous allocation, host file mapping, or one device-local allocation |
| Address and size | Nonzero base address and byte size; the descriptor does not own or free either |
| Alignment | Nonzero power of two; backing and device-mapped addresses must satisfy it |
| Owner | Nonzero logical owner ID; device-local backing also names its owning device |
| Mutability | Immutable for shared lookup/model data, or mutable for state with a single defined writer |
| Pin state | Explicit host-page registration state; device-local storage cannot be host-pinned |
| Generation | Nonzero owner-issued version to distinguish reused logical slots |
| Device mappings | Device ID, device-visible address and mapped length for each mapping; mappings must cover the region and are separate from canonical host backing |
| In-flight references | Count of CPU/GPU operations that may still access backing or mappings |
| Lifecycle | `LIVE` accepts new references/mappings; `RETIRING` rejects new work and waits for references/mappings to drain; `RELEASED` is terminal |

An owner may release/free the backing only after retirement succeeds and finalization reaches `RELEASED`. A region with in-flight references cannot be unmapped. The contract module carries metadata only: it never allocates, registers, maps, copies or frees memory.

## State transitions and errors

```text
UNINITIALIZED --init(valid descriptor)--> LIVE
LIVE --acquire/release--> LIVE
LIVE --begin_retire--> RETIRING
RETIRING --release/unmap--> RETIRING
RETIRING --finalize, references=0, mappings=0--> RELEASED
```

`INVALID` means descriptor, address, alignment or range validation failed; `STATE` means an operation is illegal in the current state or references an unknown device; `BUSY` means in-flight work prevents metadata mutation/finalization; `CAPACITY` means caller-supplied mapping storage is full; `OVERFLOW` means a reference count cannot be incremented safely. Failed operations leave the descriptor unchanged.

The caller owns the descriptor's backing allocation and mapping-array storage. All state operations must be serialized externally by the eventual manager; this prototype does not use atomics or locks. Callers must not treat a host mapping as local VRAM. Device-local backing has one owning device; peer mappings are a separate capability and are outside this contract.

## Implementation and validation boundary

`shared/memory_region.{h,c}` provides a non-owning state model and `make test-memory-region` verifies valid transitions, two-device mapping identity, capacity and alignment checks, mutation while work is in flight, retirement, finalization, invalid ownership and post-release rejection. The test binary is compiled for baseline x86-64 and audited for absence of AVX instructions.

This P3.1 contract alone does not establish file mapping, page registration, CUDA device mapping, transfer behavior, concurrency safety, multi-GPU parity, table lookup correctness or runtime memory policy. P3.2 now supplies a generic read-only file mapping primitive; page registration, CUDA device mapping, transfers, concurrency integration, table parsing/lookups, parity and runtime policy remain P3.3 onward and must use actual P0 model/table artifacts and supported-device evidence.
