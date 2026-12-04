#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef SAFE_Q4
extern void matmul_q4_0_range_scalar_safe(const void *weights, const float *x, float *out,
                                          uint64_t k, uint64_t row_start, uint64_t row_end);
#else
extern void matmul_q4_0_range(const void *weights, const float *x, float *out,
                              uint64_t k, uint64_t row_start, uint64_t row_end);
#endif

static int read_exact(void *ptr, size_t length) {
    unsigned char *dst = ptr;
    while (length) {
        size_t got = fread(dst, 1, length, stdin);
        if (!got) return 0;
        dst += got;
        length -= got;
    }
    return 1;
}

int main(void) {
#ifndef SAFE_Q4
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") ||
        !__builtin_cpu_supports("f16c")) {
        fputs("SKIP: Q4_0 AVX2 kernel needs AVX2/FMA/F16C; kernel not executed\n", stderr);
        return 77;
    }
#endif
    uint32_t rows, cols, row_start, row_end;
    if (!read_exact(&rows, sizeof(rows)) || !read_exact(&cols, sizeof(cols)) ||
        !read_exact(&row_start, sizeof(row_start)) || !read_exact(&row_end, sizeof(row_end))) return 2;
    if (!rows || rows > 4096 || !cols || cols > 65536 || (cols % 32) ||
        row_start > row_end || row_end > rows) return 2;

    size_t packed_size = (size_t)rows * (cols / 32) * 18;
    size_t x_size = (size_t)cols * sizeof(float);
    unsigned char *weights = malloc(packed_size);
    unsigned char *x_storage = malloc(x_size + sizeof(float));
    float *out_storage = calloc(rows + 1, sizeof(float));
    if (!weights || !x_storage || !out_storage) return 3;
    float *x = (float *)(x_storage + sizeof(float));  /* deliberately 4-byte misaligned */
    float *out = out_storage + 1;                     /* exercise unaligned stores */
    if (!read_exact(weights, packed_size) || !read_exact(x, x_size)) return 2;

#ifdef SAFE_Q4
    matmul_q4_0_range_scalar_safe(weights, x, out, cols, row_start, row_end);
#else
    matmul_q4_0_range(weights, x, out, cols, row_start, row_end);
#endif
    int ok = fwrite(out, sizeof(float), rows, stdout) == rows;
    free(out_storage);
    free(x_storage);
    free(weights);
    return ok ? 0 : 4;
}
