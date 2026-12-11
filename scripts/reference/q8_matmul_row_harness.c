#include <stdint.h>
#include <stdio.h>

#define K 1024
#define ROW_BYTES (K + (K / 32) * 2)

extern void matmul_set_fp16(uint64_t is_fp16);
extern void quantize_x_q8_0(const float * x, uint64_t k);
extern void matmul_q8_0_range(const void * weights, const float * x, float * out,
                              uint64_t k, uint64_t r0, uint64_t r1);

static uint8_t weights[ROW_BYTES];
static float x[K];
static float out;

int main(void) {
    if (fread(weights, 1, sizeof(weights), stdin) != sizeof(weights)) return 2;
    if (fread(x, sizeof(float), K, stdin) != K) return 3;
    matmul_set_fp16(1);
    quantize_x_q8_0(x, K);
    matmul_q8_0_range(weights, x, &out, K, 0, 1);
    return fwrite(&out, sizeof(out), 1, stdout) == 1 ? 0 : 4;
}
