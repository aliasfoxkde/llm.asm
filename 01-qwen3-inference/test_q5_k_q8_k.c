#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int q5_k_dot_q8_k_scalar_safe(const void *q5_row, const void *q8_blocks,
                                     uint64_t nblocks, float *output);
extern int q5_k_matvec_q8_k_scalar_safe(const void *q5_matrix, const void *q8_blocks,
                                         uint64_t nblocks, uint64_t total_rows,
                                         uint64_t first_row, uint64_t row_count,
                                         float *output);
extern int q5_k_row_projection(const uint8_t *blocks, int64_t nblocks,
                               const float *activation, float *projection);

enum { Q5_K_BLOCK_BYTES = 176, Q8_K_BLOCK_BYTES = 292, QK_K = 256, MAX_BLOCKS = 512 };

static int read_exact(void *buffer, size_t length) {
    uint8_t *cursor = buffer;
    while (length) {
        size_t count = fread(cursor, 1, length, stdin);
        if (!count) return 0;
        cursor += count;
        length -= count;
    }
    return 1;
}

static int invalid_row_cases(void) {
    uint8_t byte = 0;
    float output = 0.0f;
    return q5_k_dot_q8_k_scalar_safe(NULL, &byte, 1, &output) == 1 &&
           q5_k_dot_q8_k_scalar_safe(&byte, NULL, 1, &output) == 1 &&
           q5_k_dot_q8_k_scalar_safe(&byte, &byte, 0, &output) == 1 &&
           q5_k_dot_q8_k_scalar_safe(&byte, &byte, UINT64_C(0x100000000), &output) == 1 &&
           q5_k_dot_q8_k_scalar_safe(&byte, &byte, 1, NULL) == 1;
}

static int invalid_matvec_cases(void) {
    uint8_t byte = 0;
    float output = 0.0f;
    return q5_k_matvec_q8_k_scalar_safe(NULL, &byte, 1, 1, 0, 1, &output) == 1 &&
           q5_k_matvec_q8_k_scalar_safe(&byte, NULL, 1, 1, 0, 1, &output) == 1 &&
           q5_k_matvec_q8_k_scalar_safe(&byte, &byte, 0, 1, 0, 1, &output) == 1 &&
           q5_k_matvec_q8_k_scalar_safe(&byte, &byte, UINT64_C(0x100000000), 1, 0, 1, &output) == 1 &&
           q5_k_matvec_q8_k_scalar_safe(&byte, &byte, 1, 0, 0, 1, &output) == 1 &&
           q5_k_matvec_q8_k_scalar_safe(&byte, &byte, 1, 1, 1, 1, &output) == 1 &&
           q5_k_matvec_q8_k_scalar_safe(&byte, &byte, 1, 1, 0, 0, &output) == 1 &&
           q5_k_matvec_q8_k_scalar_safe(&byte, &byte, 1, 1, 0, 2, &output) == 1 &&
           q5_k_matvec_q8_k_scalar_safe(&byte, &byte, 1, 1, 0, 1, NULL) == 1 &&
           q5_k_matvec_q8_k_scalar_safe(&byte, &byte, 1, UINT64_C(0x100000000), 0, 1, &output) == 1;
}

static int run_matvec(void) {
    uint32_t nblocks, rows, row_start, row_count;
    if (!read_exact(&nblocks, sizeof(nblocks)) || !read_exact(&rows, sizeof(rows)) ||
        !read_exact(&row_start, sizeof(row_start)) || !read_exact(&row_count, sizeof(row_count))) return 2;
    if (!nblocks || nblocks > MAX_BLOCKS || !rows || rows > 4096 || !row_count ||
        row_start > rows || row_count > rows - row_start) return 2;

    const size_t row_bytes = (size_t)nblocks * Q5_K_BLOCK_BYTES;
    const size_t q5_bytes = (size_t)rows * row_bytes;
    const size_t q8_bytes = (size_t)nblocks * Q8_K_BLOCK_BYTES;
    const size_t width = (size_t)nblocks * QK_K;
    uint8_t *q5 = malloc(q5_bytes);
    uint8_t *q8 = malloc(q8_bytes);
    float *activation = malloc(width * sizeof(*activation));
    float *actual = malloc(((size_t)row_count + 1) * sizeof(*actual));
    float *reference = malloc((size_t)row_count * sizeof(*reference));
    if (!q5 || !q8 || !activation || !actual || !reference) return 3;
    if (!read_exact(q5, q5_bytes) || !read_exact(q8, q8_bytes)) return 2;

    for (uint32_t block = 0; block < nblocks; ++block) {
        const uint8_t *q8_block = q8 + (size_t)block * Q8_K_BLOCK_BYTES;
        float scale;
        __builtin_memcpy(&scale, q8_block, sizeof(scale));
        for (uint32_t i = 0; i < QK_K; ++i) {
            const int8_t code = (int8_t)q8_block[4 + i];
            activation[(size_t)block * QK_K + i] = scale * (float)code;
        }
    }

    actual[row_count] = 1234.5f;
    if (q5_k_matvec_q8_k_scalar_safe(q5, q8, nblocks, rows, row_start, row_count, actual) != 0 ||
        actual[row_count] != 1234.5f) return 4;
    for (uint32_t i = 0; i < row_count; ++i) {
        if (q5_k_row_projection(q5 + (size_t)(row_start + i) * row_bytes,
                                nblocks, activation, &reference[i]) != 0) return 4;
    }
    for (uint32_t i = 0; i < row_count; ++i) {
        const float pair[2] = {actual[i], reference[i]};
        if (fwrite(pair, sizeof(*pair), 2, stdout) != 2) return 5;
    }
    free(reference);
    free(actual);
    free(activation);
    free(q8);
    free(q5);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--invalid") == 0)
        return invalid_row_cases() ? 0 : 6;
    if (argc == 2 && strcmp(argv[1], "--invalid-matvec") == 0)
        return invalid_matvec_cases() ? 0 : 7;
    if (argc == 2 && strcmp(argv[1], "--matvec") == 0) return run_matvec();
    if (argc != 1) return 2;
    uint32_t nblocks;
    if (!read_exact(&nblocks, sizeof(nblocks)) || !nblocks || nblocks > MAX_BLOCKS) return 2;

    const size_t q5_bytes = (size_t)nblocks * Q5_K_BLOCK_BYTES;
    const size_t q8_bytes = (size_t)nblocks * Q8_K_BLOCK_BYTES;
    const size_t width = (size_t)nblocks * QK_K;
    uint8_t *q5 = malloc(q5_bytes);
    uint8_t *q8 = malloc(q8_bytes);
    float *activation = malloc(width * sizeof(*activation));
    if (!q5 || !q8 || !activation) return 3;
    if (!read_exact(q5, q5_bytes) || !read_exact(q8, q8_bytes)) return 2;

    for (uint32_t block = 0; block < nblocks; ++block) {
        const uint8_t *q8_block = q8 + (size_t)block * Q8_K_BLOCK_BYTES;
        float scale;
        __builtin_memcpy(&scale, q8_block, sizeof(scale));
        for (uint32_t i = 0; i < QK_K; ++i) {
            const int8_t code = (int8_t)q8_block[4 + i];
            activation[(size_t)block * QK_K + i] = scale * (float)code;
        }
    }

    float assembly_value = 0.0f;
    float reference_value = 0.0f;
    if (q5_k_dot_q8_k_scalar_safe(q5, q8, nblocks, &assembly_value) != 0 ||
        q5_k_row_projection(q5, nblocks, activation, &reference_value) != 0) return 4;
    const float results[2] = { assembly_value, reference_value };
    const int ok = fwrite(results, sizeof(*results), 2, stdout) == 2;
    free(activation);
    free(q8);
    free(q5);
    return ok ? 0 : 5;
}
