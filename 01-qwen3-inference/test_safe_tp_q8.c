#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern uint64_t tp_init(uint64_t n_threads);
extern void tp_shutdown(void);
extern void tp_matmul_q8_0_scalar_safe(const void *weights, const float *x,
                                       float *out, uint64_t rows, uint64_t k);
extern void matmul_q8_0_range_scalar_safe(const void *weights, const float *x,
                                          float *out, uint64_t k,
                                          uint64_t row0, uint64_t row1);
extern void matmul_set_fp16_safe(uint64_t enabled);

static int run(uint64_t requested_threads, const uint8_t *weights,
               const float *x, const float *expected) {
    float output[7];
    for (unsigned i = 0; i < 7; ++i) output[i] = NAN;
    const uint64_t actual_threads = tp_init(requested_threads);
    if (actual_threads != requested_threads) {
        fprintf(stderr, "threadpool returned %llu threads, requested %llu\n",
                (unsigned long long)actual_threads,
                (unsigned long long)requested_threads);
        return 1;
    }
    tp_matmul_q8_0_scalar_safe(weights, x, output, 7, 32);
    for (unsigned i = 0; i < 7; ++i) {
        if (!isfinite(output[i]) || fabsf(output[i] - expected[i]) > 2e-4f) {
            fprintf(stderr, "threadpool scalar Q8 mismatch threads=%llu row=%u got=%g expected=%g\n",
                    (unsigned long long)requested_threads, i, output[i], expected[i]);
            tp_shutdown();
            return 1;
        }
    }
    tp_shutdown();
    return 0;
}

int main(void) {
    enum { ROWS = 7, K = 32, STRIDE = 34 };
    uint8_t weights[ROWS * STRIDE];
    float x[K], expected[ROWS];
    for (unsigned k = 0; k < K; ++k)
        x[k] = ((int)(k % 11) - 5) * 0.125f;
    for (unsigned row = 0; row < ROWS; ++row) {
        float sum = 0.0f;
        for (unsigned k = 0; k < K; ++k) {
            const int8_t q = (int8_t)((int)((k * 7 + row * 3) % 31) - 15);
            weights[row * STRIDE + k] = (uint8_t)q;
            sum += (float)q * x[k];
        }
        weights[row * STRIDE + K] = 0x00;
        weights[row * STRIDE + K + 1] = 0x3c;
        expected[row] = sum;
    }
    matmul_set_fp16_safe(1);
    float direct[ROWS];
    matmul_q8_0_range_scalar_safe(weights, x, direct, K, 0, ROWS);
    for (unsigned i = 0; i < ROWS; ++i) {
        if (fabsf(direct[i] - expected[i]) > 2e-4f) {
            fprintf(stderr, "direct scalar Q8 mismatch row=%u got=%g expected=%g\n",
                    i, direct[i], expected[i]);
            return 1;
        }
    }
    if (run(1, weights, x, expected)) return 1;
    if (run(3, weights, x, expected)) return 1;
    puts("threadpool scalar Q8 matches oracle at 1 and 3 threads");
    return 0;
}
