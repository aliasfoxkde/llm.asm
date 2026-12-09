#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int q4_k_dot_q8_k_scalar_safe(const void *, const void *, uint64_t, float *);
extern int q4_k_q8_k_projection_oracle(const uint8_t *, const uint8_t *, uint64_t, float *);

enum { Q4_BYTES = 144, Q8_BYTES = 292, MAX_BLOCKS = 512 };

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
    uint8_t q4[Q4_BYTES] = {0}, q8[Q8_BYTES] = {0};
    float output = 0;
    return q4_k_dot_q8_k_scalar_safe(NULL, q8, 1, &output) &&
           q4_k_dot_q8_k_scalar_safe(q4, NULL, 1, &output) &&
           q4_k_dot_q8_k_scalar_safe(q4, q8, 0, &output) &&
           q4_k_dot_q8_k_scalar_safe(q4, q8, UINT64_C(0x100000000), &output) &&
           q4_k_dot_q8_k_scalar_safe(q4, q8, 1, NULL);
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--invalid") == 0) return invalid_cases() ? 0 : 6;
    if (argc != 1) return 2;
    uint32_t nblocks;
    if (!read_exact(&nblocks, sizeof(nblocks)) || !nblocks || nblocks > MAX_BLOCKS) return 2;
    const size_t q4_bytes = (size_t)nblocks * Q4_BYTES;
    const size_t q8_bytes = (size_t)nblocks * Q8_BYTES;
    uint8_t *q4 = malloc(q4_bytes), *q8 = malloc(q8_bytes);
    if (!q4 || !q8) return 3;
    if (!read_exact(q4, q4_bytes) || !read_exact(q8, q8_bytes)) return 2;
    float assembly = 0, reference = 0;
    if (q4_k_dot_q8_k_scalar_safe(q4, q8, nblocks, &assembly) ||
        q4_k_q8_k_projection_oracle(q4, q8, nblocks, &reference)) return 4;
    const float result[2] = {assembly, reference};
    const int ok = fwrite(result, sizeof(float), 2, stdout) == 2;
    free(q8); free(q4);
    return ok ? 0 : 5;
}
