#include "../shared/inkling_iq4_xs_runtime.h"

#include <cpuid.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int iq4_xs_q8_k_projection_reference(const uint8_t *, const uint8_t *,
                                             uint64_t, double *);
extern int iq4_xs_dot_q8_k_scalar_safe(const void *, const void *, uint64_t, float *);
extern int iq4_xs_dot_q8_k_sse41_safe(const void *, const void *, uint64_t, float *);

static uint32_t rng_state = UINT32_C(0x5a17c39d);

static int supports_sse41(void) {
    unsigned int eax = 0;
    unsigned int ebx = 0;
    unsigned int ecx = 0;
    unsigned int edx = 0;
    const unsigned int required = bit_SSSE3 | bit_SSE4_1;
    return __get_cpuid(1, &eax, &ebx, &ecx, &edx) && (ecx & required) == required;
}

static uint32_t next_random(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

static int test_blocks(uint64_t blocks) {
    const uint64_t rows = 3;
    const uint64_t width = blocks * 256;
    const uint64_t row_bytes = blocks * INKLING_IQ4_XS_BLOCK_BYTES;
    const uint64_t q8_bytes = blocks * INKLING_Q8_K_BLOCK_BYTES;
    uint8_t *weights = (uint8_t *)calloc((size_t)(rows * row_bytes), 1);
    uint8_t *activation = (uint8_t *)calloc((size_t)q8_bytes, 1);
    if (!weights || !activation) return 1;

    for (uint64_t row = 0; row < rows; ++row) {
        for (uint64_t block = 0; block < blocks; ++block) {
            uint8_t *w = weights + row * row_bytes + block * 136;
            w[0] = 0x00;
            w[1] = 0x30; /* IQ4_XS block scale 0.125. */
            w[2] = (uint8_t)next_random();
            w[3] = (uint8_t)next_random();
            for (uint32_t i = 4; i < 136; ++i) w[i] = (uint8_t)next_random();
        }
    }
    for (uint64_t block = 0; block < blocks; ++block) {
        uint8_t *x = activation + block * 292;
        const float scale = 0.003f;
        memcpy(x, &scale, sizeof(scale));
        for (uint32_t i = 0; i < 256; ++i)
            x[4 + i] = (uint8_t)((int32_t)(next_random() % 255) - 127);
    }

    for (uint64_t row = 0; row < rows; ++row) {
        inkling_iq4_xs_tensor_range view = {
            INKLING_GGML_TYPE_IQ4_XS, 2, {width, rows}, rows * row_bytes,
            row, 1, row_bytes, weights + row * row_bytes,
        };
        float actual = 0.0f;
        float scalar = 0.0f;
        float vector = 0.0f;
        double expected = 0.0;
        if (inkling_iq4_xs_project_range(&view, activation, blocks, &actual) != 0 ||
            iq4_xs_dot_q8_k_scalar_safe(weights + row * row_bytes, activation,
                                        blocks, &scalar) != 0 ||
            iq4_xs_q8_k_projection_reference(weights + row * row_bytes, activation,
                                              blocks, &expected) != 0) {
            free(activation);
            free(weights);
            return 2;
        }
        vector = scalar;
        if (supports_sse41() &&
            iq4_xs_dot_q8_k_sse41_safe(weights + row * row_bytes, activation,
                                       blocks, &vector) != 0) {
            free(activation);
            free(weights);
            return 2;
        }
        if (fabs((double)scalar - (double)vector) > 0.02 + fabs((double)scalar) * 2e-5 ||
            fabs((double)actual - (double)vector) > 0.02 + fabs((double)vector) * 2e-5) {
            fprintf(stderr, "blocks=%llu row=%llu scalar=%.9g vector=%.9g dispatch=%.9g\n",
                    (unsigned long long)blocks, (unsigned long long)row,
                    scalar, vector, actual);
            free(activation);
            free(weights);
            return 4;
        }
        const double error = fabs((double)actual - expected);
        const double tolerance = 0.02 + fabs(expected) * 2e-5;
        if (error > tolerance) {
            fprintf(stderr, "blocks=%llu row=%llu error=%.9g tolerance=%.9g\n",
                    (unsigned long long)blocks, (unsigned long long)row,
                    error, tolerance);
            free(activation);
            free(weights);
            return 3;
        }
    }
    free(activation);
    free(weights);
    return 0;
}

static int test_invalid_view(void) {
    uint8_t weight[136] = {0};
    uint8_t activation[292] = {0};
    float output = 0.0f;
    inkling_iq4_xs_tensor_range view = {
        INKLING_GGML_TYPE_IQ4_XS, 2, {256, 1}, sizeof(weight),
        0, 1, sizeof(weight), weight,
    };
    if (inkling_iq4_xs_project_range(&view, activation, 1, &output) != 0) return 1;
    view.ggml_type_id = 20;
    if (!inkling_iq4_xs_project_range(&view, activation, 1, &output)) return 2;
    view.ggml_type_id = INKLING_GGML_TYPE_IQ4_XS;
    view.dimensions[0] = 255;
    if (!inkling_iq4_xs_project_range(&view, activation, 1, &output)) return 3;
    view.dimensions[0] = 256;
    view.tensor_byte_size++;
    if (!inkling_iq4_xs_project_range(&view, activation, 1, &output)) return 4;
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--invalid") == 0)
        return test_invalid_view() ? 1 : 0;
    if (argc != 1) return 2;
    const uint64_t sizes[] = {1, 2, 9};
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i)
        if (test_blocks(sizes[i]) != 0) return 3;
    puts("PASS IQ4_XS x Q8_K NASM runtime vs independent scalar projection oracle");
    return 0;
}
