#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern uint64_t tp_init(uint64_t n_threads);
extern void tp_shutdown(void);
#ifdef SAFE_TP_Q4
extern void tp_matmul_q4_0_scalar_safe(const void *weights, const float *x,
                                       float *out, uint64_t rows, uint64_t k);
#else
extern void tp_matmul_q4_0(const void *weights, const float *x,
                           float *out, uint64_t rows, uint64_t k);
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

int main(int argc, char **argv) {
#ifndef SAFE_TP_Q4
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") ||
        !__builtin_cpu_supports("f16c")) {
        fputs("SKIP: Q4_0 AVX2 threadpool requires AVX2/FMA/F16C\n", stderr);
        return 77;
    }
#endif
    if (argc != 2) return 2;
    char *end = NULL;
    unsigned long requested = strtoul(argv[1], &end, 10);
    if (!end || *end || requested < 1 || requested > 64) return 2;

    uint32_t rows, cols, row_start, row_end;
    if (!read_exact(&rows, sizeof(rows)) || !read_exact(&cols, sizeof(cols)) ||
        !read_exact(&row_start, sizeof(row_start)) || !read_exact(&row_end, sizeof(row_end))) return 2;
    if (!rows || rows > 4096 || !cols || cols > 65536 || (cols % 32) ||
        row_start > row_end || row_end > rows) return 2;

    size_t row_bytes = (size_t)(cols / 32) * 18;
    size_t weight_bytes = (size_t)rows * row_bytes;
    size_t x_bytes = (size_t)cols * sizeof(float);
    unsigned char *weights = malloc(weight_bytes);
    unsigned char *x_storage = malloc(x_bytes + sizeof(float));
    float *out = calloc(rows, sizeof(float));
    if (!weights || !x_storage || !out) return 3;
    float *x = (float *)(x_storage + sizeof(float));
    if (!read_exact(weights, weight_bytes) || !read_exact(x, x_bytes)) return 2;

    uint64_t actual = tp_init(requested);
    if (actual != requested) {
        fprintf(stderr, "threadpool returned %llu threads, requested %lu\n",
                (unsigned long long)actual, requested);
        return 4;
    }
    if (row_start < row_end) {
#ifdef SAFE_TP_Q4
        tp_matmul_q4_0_scalar_safe(weights + (size_t)row_start * row_bytes, x,
                                   out + row_start, row_end - row_start, cols);
#else
        tp_matmul_q4_0(weights + (size_t)row_start * row_bytes, x,
                       out + row_start, row_end - row_start, cols);
#endif
    }
    tp_shutdown();
    int ok = fwrite(out, sizeof(float), rows, stdout) == rows;
    free(out);
    free(x_storage);
    free(weights);
    return ok ? 0 : 5;
}
