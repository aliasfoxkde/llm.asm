#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern float fp16_to_f32_safe(uint16_t half_bits);
extern void matmul_set_fp16_safe(uint64_t is_fp16);
extern void dequant_row_q8_0_scalar_safe(const void *row, float *out, uint64_t k);
extern void matmul_q8_0_range_scalar_safe(const void *weights, const float *x,
                                          float *out, uint64_t k,
                                          uint64_t row0, uint64_t row1);

#define ROWS 9
#define MAX_K 256

static int test_fp16_conversion(void) {
    static const struct { uint16_t bits; float value; } cases[] = {
        {0x0000, 0.0f}, {0x8000, -0.0f}, {0x0001, 5.960464477539063e-8f},
        {0x03ff, 6.097555160522461e-5f}, {0x0400, 6.103515625e-5f},
        {0x3c00, 1.0f}, {0xc000, -2.0f}, {0x7bff, 65504.0f},
        {0x7c00, INFINITY}, {0xfc00, -INFINITY},
    };
    for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        const float got = fp16_to_f32_safe(cases[i].bits);
        if (got != cases[i].value ||
            (cases[i].bits == 0x8000 && !signbit(got))) {
            fprintf(stderr, "half conversion mismatch bits=0x%04x got=%g expected=%g\n",
                    cases[i].bits, got, cases[i].value);
            return 1;
        }
    }
    if (!isnan(fp16_to_f32_safe(0x7e00))) {
        fputs("half NaN conversion mismatch\n", stderr);
        return 1;
    }
    return 0;
}

static int run_case(uint64_t k, int fp16) {
    const uint64_t blocks = k / 32;
    const uint64_t scale_bytes = fp16 ? 2 : 4;
    const uint64_t stride = k + blocks * scale_bytes;
    uint8_t weights[ROWS * (MAX_K + (MAX_K / 16) * 2)];
    float x[MAX_K], dequant[MAX_K], output[ROWS], expected[ROWS];
    const uint16_t half_scales[] = {0x3000, 0x2c00, 0x2800};
    memset(weights, 0, sizeof(weights));
    for (uint64_t i = 0; i < k; ++i)
        x[i] = (float)((int)((i * 17 + 9) % 61) - 30) * 0.03125f;

    for (uint64_t row = 0; row < ROWS; ++row) {
        uint8_t *row_data = weights + row * stride;
        for (uint64_t i = 0; i < k; ++i) {
            const int q = (int)((row * 53 + i * 29 + 7) % 255) - 127;
            ((int8_t *)row_data)[i] = (int8_t)q;
        }
        for (uint64_t b = 0; b < blocks; ++b) {
            if (fp16) {
                memcpy(row_data + k + b * 2, &half_scales[b % 3], 2);
            } else {
                const float scale = b % 3 == 0 ? 0.125f : b % 3 == 1 ? 0.0625f : 0.03125f;
                memcpy(row_data + k + b * 4, &scale, 4);
            }
        }
    }

    matmul_set_fp16_safe((uint64_t)fp16);
    for (uint64_t row = 0; row < ROWS; ++row) {
        const uint8_t *row_data = weights + row * stride;
        volatile float row_sum = 0.0f;
        for (uint64_t b = 0; b < blocks; ++b) {
            float scale;
            if (fp16) {
                uint16_t bits;
                memcpy(&bits, row_data + k + b * 2, 2);
                scale = fp16_to_f32_safe(bits);
            } else {
                memcpy(&scale, row_data + k + b * 4, 4);
            }
            volatile float block_sum = 0.0f;
            for (uint64_t j = 0; j < 32; ++j) {
                const int8_t q = ((const int8_t *)row_data)[b * 32 + j];
                block_sum += (float)q * x[b * 32 + j];
            }
            row_sum += block_sum * scale;
        }
        expected[row] = row_sum;

        dequant_row_q8_0_scalar_safe(row_data, dequant, k);
        for (uint64_t i = 0; i < k; ++i) {
            const uint64_t b = i / 32;
            float scale;
            if (fp16) {
                uint16_t bits;
                memcpy(&bits, row_data + k + b * 2, 2);
                scale = fp16_to_f32_safe(bits);
            } else {
                memcpy(&scale, row_data + k + b * 4, 4);
            }
            const float value = ((const int8_t *)row_data)[i] * scale;
            if (fabsf(dequant[i] - value) > 1e-7f) {
                fprintf(stderr, "dequant mismatch fp16=%d K=%llu row=%llu i=%llu\n",
                        fp16, (unsigned long long)k, (unsigned long long)row,
                        (unsigned long long)i);
                return 1;
            }
        }
    }

    for (unsigned i = 0; i < ROWS; ++i) output[i] = -999.0f;
    matmul_q8_0_range_scalar_safe(weights, x, output, k, 0, ROWS);
    for (unsigned i = 0; i < ROWS; ++i) {
        if (fabsf(output[i] - expected[i]) > 2e-4f) {
            fprintf(stderr, "matmul mismatch fp16=%d K=%llu row=%u got=%g expected=%g\n",
                    fp16, (unsigned long long)k, i, output[i], expected[i]);
            return 1;
        }
    }

    for (unsigned i = 0; i < ROWS; ++i) output[i] = -999.0f;
    matmul_q8_0_range_scalar_safe(weights, x, output, k, 2, 7);
    for (unsigned i = 0; i < ROWS; ++i) {
        const float want = (i >= 2 && i < 7) ? expected[i] : -999.0f;
        if (fabsf(output[i] - want) > 2e-4f) {
            fprintf(stderr, "row-range mismatch fp16=%d K=%llu row=%u\n",
                    fp16, (unsigned long long)k, i);
            return 1;
        }
    }
    return 0;
}

int main(void) {
    if (test_fp16_conversion()) return 1;
    static const uint64_t shapes[] = {32, 64, 256};
    for (unsigned i = 0; i < sizeof(shapes) / sizeof(shapes[0]); ++i) {
        if (run_case(shapes[i], 0) || run_case(shapes[i], 1)) return 1;
    }
    puts("safe Q8: FP16 edge cases, v1/v2 dequant, full matvec and partial row ranges passed");
    return 0;
}
