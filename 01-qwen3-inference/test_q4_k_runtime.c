#include "../shared/inkling_q4_k_runtime.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int q4_k_q8_k_projection_oracle(const uint8_t *, const uint8_t *, uint64_t, float *);

enum { Q8_BYTES = 292, MAX_BLOCKS = 512, MAX_ROWS = 65536 };

static int read_exact(void *buffer, size_t length) {
    uint8_t *cursor = buffer;
    while (length) {
        size_t count = fread(cursor, 1, length, stdin);
        if (!count) return 0;
        cursor += count; length -= count;
    }
    return 1;
}

static int invalid_cases(void) {
    uint8_t payload[144] = {0}, q8[292] = {0};
    float output = 0;
    inkling_q4_k_tensor_range v = {12, 2, {256, 1}, 144, 0, 1, 144, payload};
    if (inkling_q4_k_project_range(&v, q8, 1, &output)) return 0;
    v.ggml_type_id = 14;
    if (!inkling_q4_k_project_range(&v, q8, 1, &output)) return 0;
    v.ggml_type_id = 12; v.rank = 1;
    if (!inkling_q4_k_project_range(&v, q8, 1, &output)) return 0;
    v.rank = 2; v.tensor_byte_size++;
    if (!inkling_q4_k_project_range(&v, q8, 1, &output)) return 0;
    v.tensor_byte_size = 144; v.first_row = 1;
    if (!inkling_q4_k_project_range(&v, q8, 1, &output)) return 0;
    v.first_row = 0; v.payload_byte_size++;
    if (!inkling_q4_k_project_range(&v, q8, 1, &output)) return 0;
    v.payload_byte_size = 144;
    return inkling_q4_k_project_range(NULL, q8, 1, &output) &&
           inkling_q4_k_project_range(&v, NULL, 1, &output) &&
           inkling_q4_k_project_range(&v, q8, 1, NULL);
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--invalid") == 0) return invalid_cases() ? 0 : 6;
    if (argc != 1) return 2;
    uint32_t nblocks;
    uint64_t total_rows, first_row, row_count, payload_bytes;
    if (!read_exact(&nblocks, 4) || !read_exact(&total_rows, 8) || !read_exact(&first_row, 8) ||
        !read_exact(&row_count, 8) || !read_exact(&payload_bytes, 8) || !nblocks ||
        nblocks > MAX_BLOCKS || !total_rows || total_rows > MAX_ROWS || !row_count ||
        row_count > total_rows) return 2;
    const uint64_t row_bytes = (uint64_t)nblocks * 144;
    if (row_count > SIZE_MAX / row_bytes || payload_bytes != row_count * row_bytes) return 2;
    uint8_t *q4 = malloc((size_t)payload_bytes), *q8 = malloc((size_t)nblocks * Q8_BYTES);
    float *assembly = calloc((size_t)row_count, sizeof(float));
    float *reference = calloc((size_t)row_count, sizeof(float));
    if (!q4 || !q8 || !assembly || !reference) return 3;
    if (!read_exact(q4, (size_t)payload_bytes) || !read_exact(q8, (size_t)nblocks * Q8_BYTES)) return 2;
    inkling_q4_k_tensor_range v = {12, 2, {256 * (uint64_t)nblocks, total_rows},
        total_rows * row_bytes, first_row, row_count, payload_bytes, q4};
    if (inkling_q4_k_project_range(&v, q8, nblocks, assembly)) return 4;
    for (uint64_t row = 0; row < row_count; ++row)
        if (q4_k_q8_k_projection_oracle(q4 + row * row_bytes, q8, nblocks, &reference[row])) return 4;
    for (uint64_t row = 0; row < row_count; ++row) {
        float pair[2] = {assembly[row], reference[row]};
        if (fwrite(pair, sizeof(float), 2, stdout) != 2) return 5;
    }
    free(reference); free(assembly); free(q8); free(q4);
    return 0;
}
