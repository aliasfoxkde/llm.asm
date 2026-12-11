# P1.361 — Read-only BF16 tensor-range mapping

## Implementation

Added `inkling_bf16_map_rows` and explicit `inkling_bf16_unmap` ownership in `shared/inkling_bf16_mapping.{h,c}`. The binder consumes an already-open file descriptor and metadata from the validated GGUF catalog. It rechecks device, inode and file size; requires BF16 type 30, rank 2, aligned offset, valid `[input_width, output_rows]` dimensions, exact payload byte size, in-file tensor extent and a nonempty in-range row span. It maps only the selected rows with `PROT_READ | MAP_PRIVATE`, and writes the output mapping object only after success. A nonempty destination is rejected.

The caller must hash/validate the source on the same open file descriptor before capturing device/inode/size identity and constructing catalog metadata, then keep the file immutable while mapped. Stat identity does not detect in-place content changes. This helper does not parse GGUF or compute SHA-256, so it is a typed bounded mapping primitive, not a complete loader or verified catalog implementation.

## Validation

The C harness creates an unlinked temporary file with a synthetic BF16 matrix, maps rows 1–2 and verifies every mapped value. It exercises rejection for occupied destination, stale inode/size, negative fd, wrong type/rank/dimensions/byte count/alignment, zero and out-of-range row spans, and out-of-file/overflowing offsets.

- Local Ryzen 7 5700U: strict `-Wall -Wextra -Werror -Wconversion -Wsign-conversion` build and harness passed.
- T5500 Xeon X5675 at `192.168.0.203`: same strict build and harness passed.
- No model payload or GPU was used.

Machine-readable command and source-hash evidence: [validation manifest](evidence/2026-12-07-p1-361-validation.json).

**Limit:** this validates mapping and descriptor safety only. P1.362 connects a pinned actual BF16 tensor through the catalog/reader and this binder into the generic operator; it still will not establish complete model inference.
