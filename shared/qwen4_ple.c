#include "qwen4_ple.h"

#include <stdint.h>

qwen4_ple_result qwen4_ple_table_validate(const qwen4_ple_table *table,
                                          size_t file_size) {
    uint64_t max_row = 0;
    uint64_t row_bytes;
    uint64_t payload_bytes;
    uint32_t expected_heads;
    uint32_t head;

    if (!table || table->ngram_size < 2 ||
        table->ngram_size > QWEN4_PLE_MAX_NGRAM ||
        !table->heads_per_ngram || !table->row_width ||
        !table->element_size || !table->table_rows)
        return QWEN4_PLE_INVALID;
    expected_heads = (table->ngram_size - 1) * table->heads_per_ngram;
    if (expected_heads != table->head_count ||
        table->head_count > QWEN4_PLE_MAX_HEADS)
        return QWEN4_PLE_INVALID;
    for (head = 0; head < table->ngram_size; ++head) {
        if (!table->multipliers[head]) return QWEN4_PLE_INVALID;
    }
    for (head = 0; head < table->head_count; ++head) {
        uint64_t end;
        if (!table->head_vocab_sizes[head]) return QWEN4_PLE_INVALID;
        end = (uint64_t)table->head_offsets[head] +
              table->head_vocab_sizes[head];
        if (end > INT32_MAX) return QWEN4_PLE_BOUNDS;
        if (end > max_row) max_row = end;
    }
    if (max_row > table->table_rows) return QWEN4_PLE_BOUNDS;
    row_bytes = (uint64_t)table->row_width * table->element_size;
    if (row_bytes / table->element_size != table->row_width ||
        table->table_rows > UINT64_MAX / row_bytes)
        return QWEN4_PLE_BOUNDS;
    payload_bytes = table->table_rows * row_bytes;
    if (table->tensor_data_offset > UINT64_MAX - payload_bytes ||
        table->tensor_data_offset + payload_bytes > file_size)
        return QWEN4_PLE_BOUNDS;
    return QWEN4_PLE_OK;
}

qwen4_ple_result qwen4_ple_build_context(
    uint32_t current_token, const int32_t *prior_tokens, size_t prior_count,
    uint32_t eos_token_id, uint32_t ngram_size, uint32_t *context,
    size_t context_capacity) {
    uint32_t step;
    int cut = 0;

    if (!context || (prior_count && !prior_tokens) || ngram_size < 2 ||
        ngram_size > QWEN4_PLE_MAX_NGRAM || context_capacity < ngram_size)
        return QWEN4_PLE_INVALID;
    context[0] = current_token;
    for (step = 1; step < ngram_size; ++step) {
        int32_t previous = step <= prior_count ? prior_tokens[step - 1] : -1;
        if (previous < 0 || (uint32_t)previous == eos_token_id) cut = 1;
        context[step] = cut ? eos_token_id : (uint32_t)previous;
    }
    return QWEN4_PLE_OK;
}

qwen4_ple_result qwen4_ple_hash_rows(const qwen4_ple_table *table,
                                     const uint32_t *context,
                                     size_t context_count, uint32_t *rows,
                                     size_t row_capacity) {
    uint32_t n;

    if (!table || !context || !rows) return QWEN4_PLE_INVALID;
    if (qwen4_ple_table_validate(table, SIZE_MAX) != QWEN4_PLE_OK)
        return QWEN4_PLE_INVALID;
    if (context_count < table->ngram_size || row_capacity < table->head_count)
        return QWEN4_PLE_INVALID;

    for (n = 2; n <= table->ngram_size; ++n) {
        uint64_t mixed = (uint64_t)context[0] * table->multipliers[0];
        uint32_t j;
        uint32_t group;
        uint32_t head_base = (n - 2) * table->heads_per_ngram;
        for (j = 1; j < n; ++j)
            mixed ^= (uint64_t)context[j] * table->multipliers[j];
        for (group = 0; group < table->heads_per_ngram; ++group) {
            uint32_t head = head_base + group;
            uint64_t row = table->head_offsets[head] +
                           mixed % table->head_vocab_sizes[head];
            if (row >= table->table_rows || row > UINT32_MAX)
                return QWEN4_PLE_BOUNDS;
            rows[head] = (uint32_t)row;
        }
    }
    return QWEN4_PLE_OK;
}

qwen4_ple_result qwen4_ple_get_row(const qwen4_ple_table *table,
                                   const readonly_file_region *file_region,
                                   uint32_t row_index,
                                   const uint8_t **row_bytes) {
    uint64_t row_size;
    uint64_t byte_offset;

    if (!table || !file_region || !row_bytes) return QWEN4_PLE_INVALID;
    if (file_region->region.state != MEMORY_REGION_LIVE ||
        file_region->region.backing != MEMORY_REGION_HOST_FILE ||
        file_region->region.mutability != MEMORY_REGION_IMMUTABLE ||
        !file_region->data || !file_region->size)
        return QWEN4_PLE_STATE;
    if (qwen4_ple_table_validate(table, file_region->size) != QWEN4_PLE_OK)
        return QWEN4_PLE_BOUNDS;
    if (row_index >= table->table_rows) return QWEN4_PLE_BOUNDS;
    row_size = (uint64_t)table->row_width * table->element_size;
    byte_offset = table->tensor_data_offset + (uint64_t)row_index * row_size;
    *row_bytes = file_region->data + (size_t)byte_offset;
    return QWEN4_PLE_OK;
}
