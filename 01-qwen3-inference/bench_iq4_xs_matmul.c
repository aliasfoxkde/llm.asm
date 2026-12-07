#define _GNU_SOURCE

#include <stdint.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { WIDTH = 2304, IQ4_XS_BLOCK_BYTES = 136, Q8_K_BLOCK_BYTES = 292 };
enum { WIDTH_BLOCKS = WIDTH / 256, TOKENS = 8, ROWS = 3072, REPETITIONS = 11 };

typedef int (*dot_kernel)(const void *, const void *, uint64_t, float *);

extern int iq4_xs_dot_q8_k_scalar_safe(const void *, const void *, uint64_t, float *);
extern int iq4_xs_dot_q8_k_sse41_safe(const void *, const void *, uint64_t, float *);
extern int quantize_q8_k_scalar_safe(const float *, uint64_t, void *);

static int read_exact(void *data, size_t size) {
    uint8_t *cursor = (uint8_t *)data;
    while (size != 0) {
        const size_t count = fread(cursor, 1, size, stdin);
        if (count == 0) return 0;
        cursor += count;
        size -= count;
    }
    return 1;
}

static uint64_t monotonic_raw_ns(void) {
    struct timespec value;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &value) != 0) return 0;
    return (uint64_t)value.tv_sec * UINT64_C(1000000000) + (uint64_t)value.tv_nsec;
}

static int run_projection(dot_kernel kernel, const uint8_t *weights,
                          const uint8_t *activations, float *output,
                          uint64_t row_bytes, uint64_t q8_bytes, double *checksum) {
    double sum = 0.0;
    for (uint32_t token = 0; token < TOKENS; ++token) {
        const uint8_t *q8 = activations + (uint64_t)token * q8_bytes;
        for (uint32_t row = 0; row < ROWS; ++row) {
            if (kernel(weights + (uint64_t)row * row_bytes, q8,
                       WIDTH_BLOCKS, &output[row]) != 0)
                return 1;
            sum += (double)output[row] * (double)(1 + row % 13);
        }
    }
    *checksum = sum;
    return 0;
}

int main(void) {
    const uint64_t row_bytes = WIDTH_BLOCKS * IQ4_XS_BLOCK_BYTES;
    const uint64_t matrix_bytes = ROWS * row_bytes;
    const uint64_t q8_bytes = WIDTH_BLOCKS * Q8_K_BLOCK_BYTES;
    const uint64_t activation_bytes = (uint64_t)TOKENS * WIDTH * sizeof(float);
    const uint64_t packed_bytes = (uint64_t)TOKENS * q8_bytes;
    uint32_t rows = 0;
    uint32_t tokens = 0;
    uint64_t input_weight_bytes = 0;
    if (!read_exact(&rows, sizeof(rows)) || !read_exact(&tokens, sizeof(tokens)) ||
        !read_exact(&input_weight_bytes, sizeof(input_weight_bytes)) ||
        rows != ROWS || tokens != TOKENS || input_weight_bytes != matrix_bytes)
        return 2;

    uint8_t *weights = (uint8_t *)malloc((size_t)matrix_bytes);
    float *activations = (float *)malloc((size_t)activation_bytes);
    uint8_t *packed = (uint8_t *)malloc((size_t)packed_bytes);
    float *output = (float *)malloc(ROWS * sizeof(*output));
    if (!weights || !activations || !packed || !output ||
        !read_exact(weights, (size_t)matrix_bytes) ||
        !read_exact(activations, (size_t)activation_bytes))
        return 3;

    for (uint32_t token = 0; token < TOKENS; ++token) {
        if (quantize_q8_k_scalar_safe(activations + (uint64_t)token * WIDTH,
                                      WIDTH_BLOCKS, packed + (uint64_t)token * q8_bytes) != 0)
            return 4;
    }

    const dot_kernel kernels[] = {iq4_xs_dot_q8_k_scalar_safe,
                                  iq4_xs_dot_q8_k_sse41_safe};
    double warmup_checksums[2] = {0.0, 0.0};
    for (size_t i = 0; i < 2; ++i)
        if (run_projection(kernels[i], weights, packed, output, row_bytes,
                           q8_bytes, &warmup_checksums[i]) != 0)
            return 5;
    const double checksum_delta = fabs(warmup_checksums[0] - warmup_checksums[1]);
    const double checksum_tolerance = 0.01 + fabs(warmup_checksums[0]) * 1e-6;
    if (checksum_delta > checksum_tolerance) return 6;

    puts("rep\torder\tvariant\tduration_ns\toutput_rows\tchecksum");
    for (uint32_t rep = 0; rep < REPETITIONS; ++rep) {
        const uint32_t first = rep & 1;
        for (uint32_t step = 0; step < 2; ++step) {
            const uint32_t variant = first ^ step;
            double checksum = 0.0;
            const uint64_t start = monotonic_raw_ns();
            if (!start || run_projection(kernels[variant], weights, packed, output,
                                         row_bytes, q8_bytes, &checksum) != 0)
                return 7;
            const uint64_t end = monotonic_raw_ns();
            if (!end || checksum != warmup_checksums[variant]) return 8;
            printf("%u\t%u\t%s\t%llu\t%u\t%.17g\n", rep, step,
                   variant == 0 ? "scalar" : "sse41",
                   (unsigned long long)(end - start), TOKENS * ROWS, checksum);
        }
    }

    free(output);
    free(packed);
    free(activations);
    free(weights);
    return 0;
}
