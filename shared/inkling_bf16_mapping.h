#ifndef LLMA_INKLLING_BF16_MAPPING_H
#define LLMA_INKLLING_BF16_MAPPING_H

#include "inkling_bf16_runtime.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Identity captured from the same open file descriptor after catalog hashing. */
typedef struct {
    uint64_t device;
    uint64_t inode;
    uint64_t file_size;
} inkling_open_file_identity;

/* Metadata supplied by the already validated GGUF inventory/catalog. */
typedef struct {
    uint32_t ggml_type_id;
    uint32_t rank;
    uint64_t dimensions[2];
    uint64_t tensor_offset;
    uint64_t tensor_byte_size;
} inkling_bf16_catalog_tensor;

/* Owns one read-only mapping; initialize to zero and unmap exactly once. */
typedef struct {
    inkling_bf16_tensor_range view;
    void *mapping_base;
    size_t mapping_size;
} inkling_bf16_mapping;

/*
 * Map a bounded row range from a catalog-validated BF16 tensor. The caller
 * must have validated the source SHA-256 on this same open fd before capturing
 * expected_identity, then keep the source immutable while mapped. This function
 * rechecks fd identity, file extent, type, rank, dimensions, byte counts, and
 * row range. Returns 0 on success; errors leave mapping unchanged. This helper
 * does not parse GGUF or hash the file; stat identity does not detect in-place
 * content changes.
 */
int inkling_bf16_map_rows(int fd, const inkling_open_file_identity *expected_identity,
                          const inkling_bf16_catalog_tensor *tensor,
                          uint64_t first_row, uint64_t row_count,
                          inkling_bf16_mapping *mapping);

/* Release a successful mapping and clear its view/ownership fields. */
int inkling_bf16_unmap(inkling_bf16_mapping *mapping);

#ifdef __cplusplus
}
#endif

#endif
