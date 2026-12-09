#ifndef LLMA_QWEN4_PLE_H
#define LLMA_QWEN4_PLE_H

#include "readonly_file_region.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QWEN4_PLE_MAX_NGRAM 8
#define QWEN4_PLE_MAX_HEADS 64

typedef enum {
    QWEN4_PLE_OK = 0,
    QWEN4_PLE_INVALID = 1,
    QWEN4_PLE_BOUNDS = 2,
    QWEN4_PLE_STATE = 3
} qwen4_ple_result;

/* Values are populated from GGUF PLE metadata and tensor dimensions. */
typedef struct {
    uint64_t multipliers[QWEN4_PLE_MAX_NGRAM];
    uint32_t head_offsets[QWEN4_PLE_MAX_HEADS];
    uint32_t head_vocab_sizes[QWEN4_PLE_MAX_HEADS];
    uint64_t table_rows;
    uint64_t tensor_data_offset;
    uint32_t ngram_size;
    uint32_t heads_per_ngram;
    uint32_t head_count;
    uint32_t row_width;
    uint32_t element_size;
    uint32_t eos_token_id;
} qwen4_ple_table;

qwen4_ple_result qwen4_ple_table_validate(const qwen4_ple_table *table,
                                          size_t file_size);

/* Prior tokens are newest first; negative values represent missing history. */
qwen4_ple_result qwen4_ple_build_context(
    uint32_t current_token, const int32_t *prior_tokens, size_t prior_count,
    uint32_t eos_token_id, uint32_t ngram_size, uint32_t *context,
    size_t context_capacity);

/* Context must be EOS-normalized; current token is at index zero. */
qwen4_ple_result qwen4_ple_hash_rows(const qwen4_ple_table *table,
                                     const uint32_t *context,
                                     size_t context_count, uint32_t *rows,
                                     size_t row_capacity);

/* Return one raw encoded row from an active immutable file mapping. */
qwen4_ple_result qwen4_ple_get_row(const qwen4_ple_table *table,
                                   const readonly_file_region *file_region,
                                   uint32_t row_index,
                                   const uint8_t **row_bytes);

#ifdef __cplusplus
}
#endif

#endif
