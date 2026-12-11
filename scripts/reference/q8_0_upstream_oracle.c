/* Minimal compiled transcription of pinned ggml block_q8_0/dequantize_row_q8_0. */
#include <stdint.h>

int ggml_q8_0_dequantize_fixture(const uint8_t * blocks, int64_t nblocks, float * out) {
    if (blocks == 0 || out == 0 || nblocks < 0) return 1;
    for (int64_t i = 0; i < nblocks; ++i) {
        const uint8_t * block = blocks + i * 34;
        const uint16_t scale_bits = (uint16_t) block[0] | ((uint16_t) block[1] << 8);
        union { uint16_t u; _Float16 f; } scale;
        scale.u = scale_bits;
        const float d = (float) scale.f;
        for (int64_t j = 0; j < 32; ++j) {
            const int8_t q = (int8_t) block[2 + j];
            out[i * 32 + j] = (float) q * d;
        }
    }
    return 0;
}
