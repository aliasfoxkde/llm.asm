#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int q6_k_dot_q8_k_scalar_safe(const void *q6_row, const void *q8_blocks,
                                     uint64_t nblocks, float *output);
extern int q6_k_q8_k_projection_oracle(const uint8_t *q6, const uint8_t *q8,
                                       uint64_t nblocks, float *output);

enum { Q6_K_BLOCK_BYTES = 210, Q8_K_BLOCK_BYTES = 292, MAX_BLOCKS = 512 };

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

static int invalid_cases(void) {
    uint8_t byte = 0;
    float output = 0.0f;
    return q6_k_dot_q8_k_scalar_safe(NULL, &byte, 1, &output) == 1 &&
           q6_k_dot_q8_k_scalar_safe(&byte, NULL, 1, &output) == 1 &&
           q6_k_dot_q8_k_scalar_safe(&byte, &byte, 0, &output) == 1 &&
           q6_k_dot_q8_k_scalar_safe(&byte, &byte, UINT64_C(0x100000000), &output) == 1 &&
           q6_k_dot_q8_k_scalar_safe(&byte, &byte, 1, NULL) == 1;
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--invalid") == 0) return invalid_cases() ? 0 : 6;
    if (argc != 1) return 2;
    uint32_t nblocks;
    if (!read_exact(&nblocks, sizeof(nblocks)) || !nblocks || nblocks > MAX_BLOCKS) return 2;
    const size_t q6_bytes = (size_t)nblocks * Q6_K_BLOCK_BYTES;
    const size_t q8_bytes = (size_t)nblocks * Q8_K_BLOCK_BYTES;
    uint8_t *q6 = malloc(q6_bytes);
    uint8_t *q8 = malloc(q8_bytes);
    if (!q6 || !q8) return 3;
    if (!read_exact(q6, q6_bytes) || !read_exact(q8, q8_bytes)) return 2;
    float assembly = 0.0f, reference = 0.0f;
    if (q6_k_dot_q8_k_scalar_safe(q6, q8, nblocks, &assembly) != 0 ||
        q6_k_q8_k_projection_oracle(q6, q8, nblocks, &reference) != 0) return 4;
    const float result[2] = {assembly, reference};
    const int ok = fwrite(result, sizeof(*result), 2, stdout) == 2;
    free(q8);
    free(q6);
    return ok ? 0 : 5;
}
